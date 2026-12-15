"""Evaluate base or LoRA-adapted student model on public tasks without the original Skill."""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


def run_tool_bash(workdir, command):
    res = subprocess.run(
        ['bash', '--noprofile', '--norc', '-c', command],
        cwd=str(workdir),
        capture_output=True,
        text=True,
        timeout=25,
    )
    return (res.stdout + res.stderr)[-6000:] + f'\n[exit {res.returncode}]'


def grade_openpyxl(task, orig_path, fixed_path):
    from openpyxl import load_workbook

    if not fixed_path.exists():
        return False, 'missing fixed.xlsx'
    orig = load_workbook(orig_path).active
    wb = load_workbook(fixed_path)
    ws = wb.active
    for addr in task['targets']:
        if ws[addr].data_type != 'f':
            return False, f'{addr} is not a live formula'
    if shutil.which('soffice'):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'out'
            out.mkdir()
            shutil.copyfile(fixed_path, Path(tmp) / 'fixed.xlsx')
            subprocess.run(
                ['soffice', '--headless', '--convert-to', 'xlsx', '--outdir', str(out), str(Path(tmp) / 'fixed.xlsx')],
                check=True,
                capture_output=True,
                timeout=30,
            )
            calc = load_workbook(out / 'fixed.xlsx', data_only=True).active
            for addr, items in task['targets'].items():
                expected = sum(orig[c].value * sign for c, sign in items.items())
                if calc[addr].value != expected:
                    return False, f'{addr} expected {expected} got {calc[addr].value}'
    return True, 'ok'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package-dir', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--profile', default='qwen3-4b-lora')
    parser.add_argument('--mode', choices=['base', 'adapter'], required=True)
    parser.add_argument('--adapter-dir', type=Path)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--out', type=Path, default=Path('eval_report.json'))
    args = parser.parse_args()

    from peft import PeftModel
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pkg = args.package_dir
    profile = json.loads((pkg / 'profiles' / args.profile / 'profile.json').read_text())
    if args.model_dir:
        model_path = str(args.model_dir)
    else:
        try:
            from modelscope import snapshot_download

            model_path = snapshot_download(profile['base_model'], revision=profile.get('revision'))
        except ImportError:
            model_path = profile['base_model']

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map='auto')
    if args.mode == 'adapter':
        if not args.adapter_dir:
            raise ValueError('--adapter-dir is required for adapter mode')
        model = PeftModel.from_pretrained(model, str(args.adapter_dir))
    model.eval()

    tasks = [json.loads(line) for line in (pkg / 'evaluation/tasks.jsonl').read_bytes().splitlines() if line.strip()]
    tools = profile['required_tools']
    system = profile['system']
    results = []

    for task in tasks:
        with tempfile.TemporaryDirectory() as work:
            workdir = Path(work)
            orig = pkg / 'evaluation/inputs' / task['input_file']
            shutil.copyfile(orig, workdir / 'input.xlsx')
            messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': task['prompt']}]
            for _ in range(4):
                prompt = tokenizer.apply_chat_template(
                    messages, tools=tools, add_generation_prompt=True, tokenize=False, enable_thinking=False
                )
                inputs = tokenizer(prompt, add_special_tokens=False, return_tensors='pt').to(model.device)
                with torch.inference_mode():
                    out = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
                reply = tokenizer.decode(out[0][inputs['input_ids'].shape[1] :], skip_special_tokens=True)
                calls = list(re.finditer(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', reply, re.S))
                if not calls:
                    messages.append({'role': 'assistant', 'content': reply})
                    break
                call_obj = json.loads(calls[0].group(1))
                messages.append(
                    {
                        'role': 'assistant',
                        'tool_calls': [{'id': 'c0', 'type': 'function', 'function': call_obj}],
                    }
                )
                if call_obj['name'] != 'bash':
                    tool_out = f'unsupported tool in standalone eval: {call_obj["name"]}'
                else:
                    tool_out = run_tool_bash(workdir, call_obj['arguments']['command'])
                messages.append({'role': 'tool', 'tool_call_id': 'c0', 'content': tool_out})
            passed, reason = grade_openpyxl(task, orig, workdir / 'fixed.xlsx')
            results.append({'task_id': task['task_id'], 'passed': passed, 'reason': reason})

    report = {
        'mode': args.mode,
        'requires_original_skill': False,
        'total': len(results),
        'passed': sum(r['passed'] for r in results),
        'results': results,
    }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
