import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import requests


@dataclass(frozen=True)
class CleanStep:
    name: str
    args: dict[str, Any]


_DROP_STEP_NAMES = {
    "list_packages",
    "inspect_view_hierarchy",
    "take_screenshot",
    "query_docs",
    "cheat_sheet",
}


def _load_dotenv(dotenv_path: Path) -> None:
    if not dotenv_path.exists():
        return
    raw = dotenv_path.read_text(encoding="utf-8")
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key:
            continue
        os.environ.setdefault(key, value)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _coerce_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return {}


def _strip_flow_appid_header(flow_yaml: str) -> str:
    if not isinstance(flow_yaml, str):
        return ""
    lines = flow_yaml.splitlines()
    if not lines:
        return flow_yaml
    out: list[str] = []
    i = 0
    if lines[0].lstrip().startswith("appId:"):
        i = 1
        while i < len(lines) and lines[i].strip() != "---":
            i += 1
        if i < len(lines) and lines[i].strip() == "---":
            i += 1
    out.extend(lines[i:])
    return "\n".join(out).strip()


def _clean_steps(raw_steps: list[dict[str, Any]]) -> tuple[list[CleanStep], dict[str, Any]]:
    goal_reason: Optional[str] = None
    domain_app: Optional[str] = None
    cleaned: list[CleanStep] = []

    for step in raw_steps:
        name = step.get("name")
        if not isinstance(name, str) or not name:
            continue
        args = _coerce_dict(step.get("args"))

        if name == "launch_app" and domain_app is None:
            app_id = args.get("appId")
            if isinstance(app_id, str) and app_id:
                domain_app = app_id

        if name == "complete_goal" and goal_reason is None:
            reason = args.get("reason")
            if isinstance(reason, str) and reason:
                goal_reason = reason
            continue

        if name in _DROP_STEP_NAMES:
            continue

        args = {k: v for k, v in args.items() if k != "device_id"}

        if name == "run_flow" and "flow_yaml" in args:
            flow_yaml = args.get("flow_yaml")
            if isinstance(flow_yaml, str):
                args = dict(args)
                args["flow_yaml"] = _strip_flow_appid_header(flow_yaml)

        cleaned.append(CleanStep(name=name, args=args))

    deduped: list[CleanStep] = []
    prev_fingerprint: Optional[str] = None
    for step in cleaned:
        fingerprint = json.dumps({"name": step.name, "args": step.args}, sort_keys=True, ensure_ascii=False)
        if fingerprint == prev_fingerprint:
            continue
        prev_fingerprint = fingerprint
        deduped.append(step)

    meta = {"domain_app": domain_app, "goal_reason": goal_reason}
    return deduped, meta


def _infer_task_name_from_file(path: Path) -> str:
    stem = path.stem
    if "_PASS_" in stem:
        return stem.split("_PASS_", 1)[0]
    return stem


def _slugify(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "skill"


_PLACEHOLDER_RE = re.compile(r"\{\{[a-zA-Z0-9_]+\}\}")


def _collect_placeholders(obj: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, str):
        found.update(_PLACEHOLDER_RE.findall(obj))
        return found
    if isinstance(obj, list):
        for item in obj:
            found.update(_collect_placeholders(item))
        return found
    if isinstance(obj, dict):
        for v in obj.values():
            found.update(_collect_placeholders(v))
        return found
    return found


def _extract_json_object(text: str) -> str:
    if not isinstance(text, str):
        return ""
    first = text.find("{")
    last = text.rfind("}")
    if first == -1 or last == -1 or last <= first:
        return ""
    return text[first : last + 1]


def _require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _openai_compatible_chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    temperature: float = 0.0,
    max_tokens: int = 1400,
    timeout_s: int = 120,
) -> str:
    url = base_url.strip().rstrip("/") + "/chat/completions"
    verbose = os.environ.get("SKILL_DISTILL_VERBOSE", "").strip() in {"1", "true", "True", "yes", "YES"}
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    response_format = os.environ.get("SKILL_DISTILL_RESPONSE_FORMAT", "").strip()
    if response_format.lower() == "json_object":
        payload["response_format"] = {"type": "json_object"}
    start = time.time()
    resp = requests.post(url, headers=headers, json=payload, timeout=(10, timeout_s))
    elapsed_s = time.time() - start
    if verbose:
        print(f"llm_call status={resp.status_code} elapsed_s={elapsed_s:.2f} url={url}")
    if not resp.ok:
        raise RuntimeError(f"LLM request failed: {resp.status_code} URL={url} BODY={resp.text}")
    data = resp.json()
    try:
        return data["choices"][0]["message"]["content"]
    except Exception as e:
        raise RuntimeError(f"Unexpected LLM response: {data}") from e


def _build_prompt(
    *,
    task_name: str,
    domain_app: Optional[str],
    goal_reason: Optional[str],
    cleaned_steps: list[CleanStep],
    suggested_skill_id: str,
) -> list[dict[str, Any]]:
    compact_steps = [{"name": s.name, "args": s.args} for s in cleaned_steps]
    trajectory_json = json.dumps(compact_steps, ensure_ascii=False, indent=2)
    instruction = {
        "skill_id": "string",
        "domain_app": "string (Android package name)",
        "task_description": "string",
        "parameters": {"description": "string", "variables": ["{{var1}}", "{{var2}}"]},
        "high_level_workflow": ["Step 1: ...", "Step 2: ..."],
        "atomic_actions": [{"precondition": "string", "action_template": "string"}],
        "failure_warnings": {"common_mistake": "string", "correction_guideline": "string"},
    }
    user_prompt = (
        "You will distill an Android GUI trajectory into a reusable, structured Skill.\n"
        "Requirements:\n"
        "1) Remove exploration, retries, duplicated steps, docs lookups, and any irrelevant actions.\n"
        "2) Output must be a single JSON object only (no markdown, no extra text).\n"
        "3) Replace concrete, query-specific entities with semantic placeholders in the form {{placeholder_name}}.\n"
        "   - Replace user-provided strings such as filenames, note titles, message content, names, amounts, dates, times, locations, URLs, search queries.\n"
        "   - Do NOT include device ids in variables. Prefer app UI semantics over raw resource-ids if possible.\n"
        "4) Ensure parameters.variables contains every placeholder used anywhere in the JSON, and contains no unused placeholders.\n"
        "5) Keep domain_app as a package name string.\n"
        "6) Keep the workflow concise (typically 3-7 steps). Atomic actions should be actionable and general.\n"
        "7) Output all natural language fields in English.\n\n"
        f"Suggested skill_id: {suggested_skill_id}\n"
        f"Task name (from file): {task_name}\n"
        f"Observed domain_app: {domain_app or ''}\n"
        f"Goal reason (if any): {goal_reason or ''}\n\n"
        "Output JSON schema example (types):\n"
        f"{json.dumps(instruction, ensure_ascii=False, indent=2)}\n\n"
        "Trajectory (cleaned):\n"
        f"{trajectory_json}\n"
    )
    return [
        {
            "role": "system",
            "content": "You are a careful information extractor that produces strictly valid JSON.",
        },
        {"role": "user", "content": user_prompt},
    ]


def _validate_and_normalize_skill(skill: Any) -> dict[str, Any]:
    if not isinstance(skill, dict):
        raise ValueError("Skill must be a JSON object")

    required_top = ["skill_id", "domain_app", "task_description", "parameters", "high_level_workflow", "atomic_actions", "failure_warnings"]
    for k in required_top:
        if k not in skill:
            raise ValueError(f"Missing required field: {k}")

    if not isinstance(skill["skill_id"], str) or not skill["skill_id"].strip():
        raise ValueError("skill_id must be a non-empty string")
    if not isinstance(skill["domain_app"], str) or not skill["domain_app"].strip():
        raise ValueError("domain_app must be a non-empty string")

    params = skill.get("parameters")
    if not isinstance(params, dict):
        raise ValueError("parameters must be an object")
    variables = params.get("variables")
    if not isinstance(variables, list):
        raise ValueError("parameters.variables must be a list")

    used = sorted(_collect_placeholders(skill))
    used_set = set(used)

    normalized_vars: list[str] = []
    for v in variables:
        if isinstance(v, str) and _PLACEHOLDER_RE.fullmatch(v.strip()):
            normalized_vars.append(v.strip())
    normalized_set = set(normalized_vars)

    if used_set != normalized_set:
        normalized_vars = sorted(used_set)

    skill = dict(skill)
    skill["parameters"] = dict(params)
    skill["parameters"]["variables"] = normalized_vars

    skill["skill_id"] = _slugify(skill["skill_id"])
    skill["domain_app"] = skill["domain_app"].strip()
    return skill


def distill_one(
    *,
    traj_path: Path,
    out_dir: Path,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    timeout_s: int,
    dry_run: bool,
    max_retry: int,
) -> tuple[Optional[Path], dict[str, Any]]:
    raw = _read_json(traj_path)
    if not isinstance(raw, list):
        raise ValueError(f"Trajectory must be a JSON array: {traj_path}")

    cleaned_steps, meta = _clean_steps(raw)
    task_name = _infer_task_name_from_file(traj_path)
    suggested_skill_id = _slugify(f"{meta.get('domain_app') or 'android'}_{task_name}")
    messages = _build_prompt(
        task_name=task_name,
        domain_app=meta.get("domain_app"),
        goal_reason=meta.get("goal_reason"),
        cleaned_steps=cleaned_steps,
        suggested_skill_id=suggested_skill_id,
    )

    if dry_run:
        return None, {"trajectory": str(traj_path), "messages": messages}

    attempt = 0
    last_error: Optional[str] = None
    while attempt < max_retry:
        attempt += 1
        try:
            text = _openai_compatible_chat_completion(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_s=timeout_s,
            )
            extracted = _extract_json_object(text)
            if not extracted:
                raise ValueError("Model output did not contain a JSON object")
            skill_obj = json.loads(extracted)
            skill = _validate_and_normalize_skill(skill_obj)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{skill['skill_id']}.json"
            out_path.write_text(json.dumps(skill, ensure_ascii=False, indent=2), encoding="utf-8")
            return out_path, skill
        except Exception as e:
            last_error = str(e)
            time.sleep(min(2**attempt, 10))

    raise RuntimeError(f"Failed to distill skill after {max_retry} attempts: {last_error}")


def _iter_trajectory_files(traj_dir: Path, pattern: str) -> list[Path]:
    return sorted(traj_dir.glob(pattern))


def _norm_path(path: str | Path) -> str:
    return str(Path(path).resolve()).lower()


def _load_progress(progress_path: Path) -> dict[str, dict[str, Any]]:
    if not progress_path.exists():
        return {}
    progress: dict[str, dict[str, Any]] = {}
    for line in progress_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except Exception:
            continue
        if not isinstance(record, dict):
            continue
        traj = record.get("trajectory")
        if not isinstance(traj, str) or not traj.strip():
            continue
        progress[_norm_path(traj)] = record
    return progress


def _append_progress(progress_path: Path, record: dict[str, Any]) -> None:
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    with progress_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def main(argv: Optional[list[str]] = None) -> int:
    repo_root = Path(__file__).resolve().parent
    _load_dotenv(repo_root / ".env")

    parser = argparse.ArgumentParser()
    parser.add_argument("--traj_file", default="")
    parser.add_argument("--traj_dir", default=str(Path("data") / "AndroidWorldTrajectories"))
    parser.add_argument("--out_dir", default=str(Path("data") / "SkillLibrary"))
    parser.add_argument("--pattern", default="*.json")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument(
        "--temperature",
        type=float,
        default=float(os.environ.get("SKILL_DISTILL_TEMPERATURE", "0.0") or 0.0),
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=int(os.environ.get("SKILL_DISTILL_MAX_TOKENS", "1400") or 1400),
    )
    parser.add_argument(
        "--max_retry",
        type=int,
        default=int(os.environ.get("SKILL_DISTILL_MAX_RETRY", "3") or 3),
    )
    parser.add_argument(
        "--timeout_s",
        type=int,
        default=int(os.environ.get("SKILL_DISTILL_TIMEOUT_S", "300") or 300),
    )

    args = parser.parse_args(argv)

    traj_dir = Path(args.traj_dir).resolve()
    out_dir = Path(args.out_dir).resolve()

    progress_path = out_dir / "progress.jsonl"
    progress = _load_progress(progress_path) if not args.dry_run else {}

    files: list[Path]
    if args.traj_file:
        traj_file = Path(args.traj_file)
        if not traj_file.is_absolute():
            traj_file = (repo_root / traj_file).resolve()
        files = [traj_file]
    else:
        files = _iter_trajectory_files(traj_dir, args.pattern)
        if args.limit and args.limit > 0:
            files = files[: args.limit]

    base_url = os.environ.get("SKILL_DISTILL_BASE_URL") or "https://api.siliconflow.cn/v1"
    api_key = os.environ.get("SKILL_DISTILL_API_KEY") or ("DUMMY" if args.dry_run else "")
    model = os.environ.get("SKILL_DISTILL_MODEL") or ("DUMMY" if args.dry_run else "")
    if not args.dry_run:
        if not api_key:
            api_key = _require_env("SKILL_DISTILL_API_KEY")
        if not model:
            model = _require_env("SKILL_DISTILL_MODEL")

    results: list[dict[str, Any]] = []
    total = len(files)
    print("=== Skill Distillation ===")
    print(f"traj_dir={traj_dir}")
    print(f"out_dir={out_dir}")
    print(f"pattern={args.pattern} limit={args.limit or 0} overwrite={bool(args.overwrite)} dry_run={bool(args.dry_run)}")
    print(f"base_url={base_url} model={model}")
    print(f"temperature={args.temperature} max_tokens={args.max_tokens} max_retry={args.max_retry} timeout_s={args.timeout_s}")
    if not args.dry_run:
        print(f"resume_records={len(progress)} progress_file={progress_path}")
    print(f"total_files={total}")

    ok_count = 0
    skipped_count = 0
    failed_count = 0

    for i, traj_path in enumerate(files, start=1):
        traj_abs = traj_path.resolve()
        traj_key = _norm_path(traj_abs)
        print(f"[{i}/{total}] trajectory={traj_abs}")

        if not args.overwrite and not args.dry_run:
            existing_record = progress.get(traj_key)
            if isinstance(existing_record, dict) and existing_record.get("status") == "ok":
                skill_path = existing_record.get("skill_path")
                if isinstance(skill_path, str) and skill_path and Path(skill_path).exists():
                    record = {"trajectory": str(traj_abs), "status": "skipped", "skill_path": skill_path}
                    results.append(record)
                    skipped_count += 1
                    print(f"[{i}/{total}] skipped (already ok in progress): {skill_path}")
                    continue

        if not args.overwrite and not args.dry_run:
            task_name = _infer_task_name_from_file(traj_path)
            raw = _read_json(traj_path)
            cleaned_steps, meta = _clean_steps(raw if isinstance(raw, list) else [])
            suggested_skill_id = _slugify(f"{meta.get('domain_app') or 'android'}_{task_name}")
            existing = out_dir / f"{suggested_skill_id}.json"
            if existing.exists():
                record = {"trajectory": str(traj_abs), "status": "skipped", "skill_path": str(existing)}
                results.append(record)
                skipped_count += 1
                print(f"[{i}/{total}] skipped (output exists): {existing}")
                continue

        try:
            out_path, payload = distill_one(
                traj_path=traj_path,
                out_dir=out_dir,
                base_url=base_url,
                api_key=api_key,
                model=model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout_s=args.timeout_s,
                dry_run=args.dry_run,
                max_retry=args.max_retry,
            )
            if args.dry_run:
                results.append(payload)
                print(f"[{i}/{total}] dry_run ok")
            else:
                record = {"trajectory": str(traj_abs), "status": "ok", "skill_path": str(out_path)}
                _append_progress(progress_path, record)
                progress[traj_key] = record
                results.append(record)
                ok_count += 1
                print(f"[{i}/{total}] ok -> {out_path}")
        except Exception as e:
            if not args.dry_run:
                record = {"trajectory": str(traj_abs), "status": "failed", "error": str(e)}
                _append_progress(progress_path, record)
                progress[traj_key] = record
            failed_count += 1
            print(f"[{i}/{total}] failed: {e}")
            continue

    if args.dry_run:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        all_records = list(progress.values())
        all_records.sort(key=lambda r: str(r.get("trajectory") or ""))
        (out_dir / "manifest.json").write_text(json.dumps(all_records, ensure_ascii=False, indent=2), encoding="utf-8")
        print("=== Summary ===")
        print(f"ok={ok_count} skipped={skipped_count} failed={failed_count}")
        print(f"Wrote {ok_count} skills to {out_dir}")
        print(f"Manifest: {out_dir / 'manifest.json'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
