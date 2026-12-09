#!/usr/bin/env python3
"""Lambda Cloud API helper for the Caia PoC. Runs on the Mac; standard library only.

  python3 infra/lambda/cloud.py check             pre-flight: API key, SSH key, nothing billing, capacity
  python3 infra/lambda/cloud.py keys [--add NAME] SSH keys on the account; marks the one matching yours
  python3 infra/lambda/cloud.py types [--all]     1x GPU types: price and regions with capacity
  python3 infra/lambda/cloud.py launch            launch an A100 40 GB, wait until SSH works
  python3 infra/lambda/cloud.py adopt [--id ID]   use an instance you launched on the website instead
  python3 infra/lambda/cloud.py status            this project's instance: status, IP, cost so far
  python3 infra/lambda/cloud.py list              every instance on the account
  python3 infra/lambda/cloud.py terminate [--yes] terminate this project's instance
  python3 infra/lambda/cloud.py ssh-config IP     point caia-a100 at an instance by IP (no API key needed)

Two credentials, both kept on this Mac:
  API key  launches, lists and terminates instances, as the website's buttons do. Read from the
           macOS Keychain item "lambda-cloud-api" (or $LAMBDA_API_KEY). Store it once; it is typed
           at a hidden prompt and never echoed:
             security add-generic-password -a "$USER" -s lambda-cloud-api -w
  SSH key  logs in to the instance as ubuntu. Default ~/.ssh/lambda_gpu ($CAIA_SSH_KEY_FILE to change).
           Lambda installs its public half on every instance launched with it. The key's name on
           your Lambda account is found by matching the public key ($CAIA_SSH_KEY_NAME to force one).

SSH settings for this project live in ~/.ssh/caia_a100.conf, a file this script owns.
Your ~/.ssh/config is never modified. Connect with: bash infra/lambda/ssh.sh
"""
import argparse
import base64
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = os.environ.get("LAMBDA_API_BASE", "https://cloud.lambda.com/api/v1")
ROOT = Path(__file__).resolve().parents[2]
STATE_DIR = ROOT / "infra" / ".state"
STATE = STATE_DIR / "instance.json"
SESSIONS_LOG = STATE_DIR / "sessions.log"
PREFERRED = ["gpu_1x_a100_sxm4", "gpu_1x_a100"]  # 1x A100 40 GB SXM4, then PCIe
FALLBACK_PRICE = 1.99                              # $/h, used only if the API omits the price
SSH_KEY_FILE = os.path.expanduser(os.environ.get("CAIA_SSH_KEY_FILE", "~/.ssh/lambda_gpu"))
SSH_KEY_NAME = os.environ.get("CAIA_SSH_KEY_NAME", "").strip()  # empty: find it by matching the key
KEY_SHOWN = SSH_KEY_FILE.replace(os.path.expanduser("~"), "~", 1)  # for messages
SSH_CONF = Path(os.path.expanduser(os.environ.get("CAIA_SSH_CONFIG", "~/.ssh/caia_a100.conf")))
KNOWN_HOSTS = SSH_CONF.with_name("caia_known_hosts")
HOST = "caia-a100"
LIVE = ("booting", "active", "unhealthy")         # on the account and possibly billing
USABLE = ("booting", "active")                    # a session can run on these
_KEY = None


def api_key() -> str:
    global _KEY
    if _KEY:
        return _KEY
    _KEY = os.environ.get("LAMBDA_API_KEY", "").strip()
    if not _KEY:
        try:
            _KEY = subprocess.run(["security", "find-generic-password", "-s", "lambda-cloud-api", "-w"],
                                  capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            sys.exit("No Lambda API key found. Create one at https://cloud.lambda.com/api-keys, then run:\n"
                     '  security add-generic-password -a "$USER" -s lambda-cloud-api -w')
    return _KEY


def call(method: str, path: str, body=None, retry: bool = True, allow_404: bool = False):
    data = json.dumps(body).encode() if body is not None else None
    for attempt in range(1, 6):
        req = urllib.request.Request(API + path, data=data, method=method, headers={
            "Authorization": f"Bearer {api_key()}", "Content-Type": "application/json",
            "Accept": "application/json", "User-Agent": "caia-poc-cli/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode() or "{}")
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and allow_404:
                return None
            detail = exc.read().decode(errors="replace")
            try:
                err = json.loads(detail).get("error", {})
                detail = f"{err.get('message', detail)} {err.get('suggestion', '')}".strip()
            except Exception:
                pass
            if exc.code == 429 and attempt < 5:  # rate limit: about 1 request/s, launch 1 per 12 s
                time.sleep(13)
                continue
            if retry and exc.code >= 500 and attempt < 5:
                time.sleep(5 * attempt)
                continue
            hint = " Check the API key (runbook step 2)." if exc.code in (401, 403) else ""
            sys.exit(f"Lambda API {method} {path}: HTTP {exc.code}: {detail[:600]}{hint}")
        except urllib.error.URLError as exc:
            if retry and attempt < 5:
                time.sleep(5 * attempt)
                continue
            sys.exit(f"Lambda API unreachable: {exc}")
    sys.exit("Lambda API: too many retries")


def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else None


def save_state(st: dict) -> None:
    STATE.write_text(json.dumps(st, indent=2))


def get_instance(iid: str):
    """The instance's details, or None once Lambda no longer lists it."""
    res = call("GET", f"/instances/{iid}", allow_404=True)
    return (res or {}).get("data") or None


def live_instances():
    return [i for i in (call("GET", "/instances").get("data") or []) if i.get("status") in LIVE]


def name_of(value) -> str:
    return value.get("name", "?") if isinstance(value, dict) else str(value or "?")


def describe(inst) -> str:
    keys = ",".join(inst.get("ssh_key_names") or []) or "-"
    return (f"{inst.get('id')}  {inst.get('name') or '-'}  {inst.get('status')}  "
            f"{name_of(inst.get('instance_type'))}  {name_of(inst.get('region'))}  "
            f"{inst.get('ip') or '-'}  key: {keys}")


def price_of(item) -> float:
    itype = (item or {}).get("instance_type")
    cents = itype.get("price_cents_per_hour") if isinstance(itype, dict) else None
    return cents / 100 if cents else FALLBACK_PRICE


# ---------------------------------------------------------------- the SSH key

def local_public_key():
    """(type, base64 body) of the project's SSH key: from KEY.pub, else derived from KEY."""
    pub = Path(SSH_KEY_FILE + ".pub")
    text = pub.read_text() if pub.exists() else ""
    if not text and Path(SSH_KEY_FILE).exists():
        r = subprocess.run(["ssh-keygen", "-y", "-P", "", "-f", SSH_KEY_FILE], capture_output=True, text=True)
        text = r.stdout if r.returncode == 0 else ""
    parts = text.split()
    if len(parts) < 2:
        sys.exit(f"Can't read the public key of {KEY_SHOWN}. Put {pub.name} next to it, "
                 "or set CAIA_SSH_KEY_FILE to your Lambda key.")
    return parts[0], parts[1]


def fingerprint(body: str) -> str:
    """The SHA256 fingerprint ssh-keygen -l prints for this key."""
    try:
        digest = hashlib.sha256(base64.b64decode(body)).digest()
    except Exception:
        return "?"
    return "SHA256:" + base64.b64encode(digest).decode().rstrip("=")


def key_works_unattended() -> bool:
    """True if ssh can use the key without a prompt: no passphrase, or the agent already holds it."""
    r = subprocess.run(["ssh-keygen", "-y", "-P", "", "-f", SSH_KEY_FILE], capture_output=True, text=True)
    if r.returncode == 0:
        return True
    agent = subprocess.run(["ssh-add", "-l"], capture_output=True, text=True).stdout
    return fingerprint(local_public_key()[1]) in agent


def find_registered(keys, body: str):
    """Name of the Lambda SSH key whose public half matches body (the key comment is ignored)."""
    for k in keys:
        parts = str(k.get("public_key", "")).split()
        if len(parts) >= 2 and parts[1] == body:
            return k.get("name")
    return None


def key_name() -> str:
    """The name Lambda knows the project's SSH key by. Exits with the fix if anything is missing."""
    if not Path(SSH_KEY_FILE).exists():
        sys.exit(f"SSH key {KEY_SHOWN} not found. Set CAIA_SSH_KEY_FILE to your Lambda key (runbook step 1).")
    if not key_works_unattended():
        sys.exit(f"{KEY_SHOWN} has a passphrase and is not in the SSH agent, so an unattended session would "
                 f"stop at a prompt. Run once:  ssh-add --apple-use-keychain {KEY_SHOWN}")
    if SSH_KEY_NAME:
        return SSH_KEY_NAME
    name = find_registered(call("GET", "/ssh-keys").get("data") or [], local_public_key()[1])
    if not name:
        sys.exit(f"No SSH key on your Lambda account matches {KEY_SHOWN}.pub. Register it once with\n"
                 "  python3 infra/lambda/cloud.py keys --add lambda-gpu\n"
                 "or in the dashboard (SSH keys, Add SSH key), pasting the output of\n"
                 f"  cat {KEY_SHOWN}.pub")
    return name


# ---------------------------------------------------------------- SSH settings

def write_ssh_config(ip: str) -> None:
    SSH_CONF.parent.mkdir(mode=0o700, exist_ok=True)
    SSH_CONF.write_text(
        f"# Written by infra/lambda/cloud.py for the Caia PoC. Safe to delete after the project.\n"
        f"Host {HOST}\n"
        f"  HostName {ip}\n"
        f"  User ubuntu\n"
        f"  IdentityFile {SSH_KEY_FILE}\n"
        f"  IdentitiesOnly yes\n"
        f"  UserKnownHostsFile {KNOWN_HOSTS}\n"
        f"  StrictHostKeyChecking accept-new\n"
        f"  ServerAliveInterval 30\n"
        f"  ServerAliveCountMax 10\n"
        f"  ConnectTimeout 15\n"
        f"  ControlMaster auto\n"
        f"  ControlPath ~/.ssh/cm-caia-%C\n"
        f"  ControlPersist 15m\n")
    os.chmod(SSH_CONF, 0o600)
    if KNOWN_HOSTS.exists():  # each launch is a new machine; drop old host keys
        KNOWN_HOSTS.unlink()
    print(f"ssh settings written to {SSH_CONF} (HostName {ip})")


def ssh_ok() -> bool:
    r = subprocess.run(["ssh", "-F", str(SSH_CONF), "-o", "BatchMode=yes", HOST, "true"],
                       capture_output=True, text=True)
    return r.returncode == 0


def wait_ready(iid: str, t0: float) -> dict:
    """Wait until the instance is active with an IP and SSH answers; write the SSH settings."""
    while True:
        inst = get_instance(iid) or {"status": "gone"}
        status, ip = inst.get("status"), inst.get("ip")
        if status == "active" and ip:
            break
        if status in ("unhealthy", "terminated", "terminating", "preempted", "gone"):
            sys.exit(f"Instance {iid} is {status}. Check the dashboard; terminate it if it is still listed.")
        if time.time() - t0 > 20 * 60:
            sys.exit(f"Instance {iid} is not active after 20 min. Check the dashboard.")
        print(f"  {status or 'pending'} ({int(time.time() - t0)} s)", flush=True)
        time.sleep(10)
    write_ssh_config(ip)
    t1 = time.time()
    while time.time() - t1 < 10 * 60:
        if ssh_ok():
            print(f"ready: {HOST} = {ip}, {int(time.time() - t0)} s after the start")
            return inst
        time.sleep(10)
    sys.exit("The instance is active but SSH does not answer after 10 min. "
             "Check that it was launched with your key: 'cloud.py list' shows each instance's key.")


# ---------------------------------------------------------------- commands

def cmd_check(args):
    print("Lambda pre-flight check. It launches nothing and costs nothing.")
    ok = True
    data = call("GET", "/instance-types").get("data", {})  # exits with a hint if the API key is wrong
    print("  ok    API key accepted")
    if not Path(SSH_KEY_FILE).exists():
        print(f"  FAIL  SSH key {KEY_SHOWN} not found. Set CAIA_SSH_KEY_FILE to your Lambda key.")
        ok = False
    else:
        ktype, body = local_public_key()
        name = SSH_KEY_NAME or find_registered(call("GET", "/ssh-keys").get("data") or [], body)
        if name:
            print(f"  ok    {KEY_SHOWN} ({ktype}, {fingerprint(body)}) is on your account as '{name}'")
        else:
            print(f"  FAIL  {KEY_SHOWN}.pub is not on your Lambda account. "
                  "Fix: python3 infra/lambda/cloud.py keys --add lambda-gpu")
            ok = False
        if key_works_unattended():
            print("  ok    the key needs no passphrase prompt, so overnight sessions can reconnect alone")
        else:
            print(f"  FAIL  the key has a passphrase and is not in the agent. Fix: ssh-add --apple-use-keychain {KEY_SHOWN}")
            ok = False
    st = load_state()
    if st:
        inst = get_instance(st["id"])
        if inst and inst.get("status") in LIVE:
            print(f"  WARN  this project's instance {st['id']} is {inst.get('status')} and billing")
        else:
            STATE.unlink()
    live = live_instances()
    if live:
        print("  WARN  running on the account now, and billing:")
        for inst in live:
            print("          " + describe(inst))
    else:
        print("  ok    nothing is running on the account, so nothing is billing")
    if not any(name in data for name in PREFERRED):
        print(f"  FAIL  none of {PREFERRED} is offered. Send Claude the output of 'cloud.py types --all'.")
        ok = False
    for name in PREFERRED:
        item = data.get(name)
        if not item:
            continue
        regions = [r.get("name", "?") for r in item.get("regions_with_capacity_available", [])]
        desc = item.get("instance_type", {}).get("description", "")
        where = "capacity now: " + ", ".join(regions) if regions else "no capacity right now"
        print(f"  {'ok' if regions else '--':<5} {name:<18} {desc:<22} ${price_of(item):.2f}/h  {where}")
    print("READY" if ok else "NOT READY: fix the FAIL lines above")
    sys.exit(0 if ok else 1)


def cmd_keys(args):
    have_local = Path(SSH_KEY_FILE).exists() or Path(SSH_KEY_FILE + ".pub").exists()
    ktype, body = local_public_key() if have_local else (None, None)
    keys = call("GET", "/ssh-keys").get("data") or []
    if args.add:
        if not body:
            sys.exit(f"No key at {KEY_SHOWN}. Set CAIA_SSH_KEY_FILE to the key to register.")
        found = find_registered(keys, body)
        if found:
            print(f"{KEY_SHOWN} is already on your account as '{found}'. Nothing to do.")
            return
        # only the public half is sent, without its comment (which can hold an email address)
        call("POST", "/ssh-keys", {"name": args.add, "public_key": f"{ktype} {body}"}, retry=False)
        print(f"Registered the public half of {KEY_SHOWN} as '{args.add}'. The private key stays on this Mac.")
        return
    if not keys:
        print("No SSH keys on this Lambda account.")
    for k in keys:
        parts = str(k.get("public_key", "")).split()
        kbody = parts[1] if len(parts) >= 2 else ""
        mark = "*" if body and kbody == body else " "
        print(f"{mark} {str(k.get('name')):<30} {(parts[0] if parts else '?'):<12} {fingerprint(kbody) if kbody else '?'}")
    if body:
        found = find_registered(keys, body)
        if found:
            print(f"\n* = {KEY_SHOWN} ({fingerprint(body)}). Sessions launch with '{found}'.")
        else:
            print(f"\nNone of these is {KEY_SHOWN} ({fingerprint(body)}). "
                  "Register it: python3 infra/lambda/cloud.py keys --add lambda-gpu")


def cmd_types(args):
    data = call("GET", "/instance-types").get("data", {})
    for name, item in sorted(data.items()):
        if not (args.all or name.startswith("gpu_1x")):
            continue
        desc = item.get("instance_type", {}).get("description", "")
        regions = [r.get("name", "?") for r in item.get("regions_with_capacity_available", [])]
        mark = "*" if name in PREFERRED else " "
        print(f"{mark} {name:<26} {desc:<30} ${price_of(item):5.2f}/h  {', '.join(regions) or 'no capacity now'}")
    print("\n* = types this project launches, in this order")


def pick(data, wanted, region=None):
    for name in wanted:
        item = data.get(name)
        if not item:
            continue
        regions = [r.get("name") for r in item.get("regions_with_capacity_available", [])]
        if region:
            regions = [r for r in regions if r == region]
        if regions:
            east = [r for r in regions if str(r).startswith("us-east")]
            return name, (east or regions)[0], price_of(item)
    return None, None, None


def cmd_launch(args):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    old = load_state()
    if old:
        inst = get_instance(old["id"])
        if inst and inst.get("status") in LIVE:
            sys.exit(f"This project's instance {old['id']} is still {inst.get('status')} ({inst.get('ip')}). "
                     "Run the session with --attach to use it, or 'cloud.py terminate' first.")
        STATE.unlink()
    ssh_key = key_name()
    others = live_instances()
    if others and not args.allow_running:
        sys.exit("An instance is already running on this account, so launching another would bill twice:\n"
                 + "\n".join("  " + describe(i) for i in others)
                 + "\nIf you launched it on the website for this session, run the session with --attach.\n"
                   "If it is unrelated and should keep running, launch with --allow-running.")
    wanted = args.type or PREFERRED
    deadline = time.time() + 60 * args.wait_capacity
    while True:
        data = call("GET", "/instance-types").get("data", {})
        known = [w for w in wanted if w in data]
        if not known:
            sys.exit(f"None of {wanted} exist on this account. Run 'cloud.py types --all' and pass --type.")
        name, region, price = pick(data, known, args.region)
        if name:
            break
        if time.time() > deadline:
            sys.exit(f"No capacity for {known} right now. Nothing was launched. Try again, add "
                     "--wait-capacity 30, or see the runbook's fallback types.")
        print("no capacity yet; checking again in 60 s", flush=True)
        time.sleep(60)
    body = {"region_name": region, "instance_type_name": name, "ssh_key_names": [ssh_key],
            "file_system_names": [], "name": "caia-a100"}
    res = call("POST", "/instance-operations/launch", body, retry=False)
    iid = res["data"]["instance_ids"][0]
    save_state({"id": iid, "type": name, "region": region, "price": price, "ssh_key": ssh_key,
                "launched_at": time.time()})
    print(f"launched {iid}: {name} in {region} at ${price:.2f}/h with SSH key '{ssh_key}'.\n"
          "Lambda bills from when it passes its health checks until it is terminated.", flush=True)
    inst = wait_ready(iid, time.time())
    if inst.get("image"):
        st = load_state()
        st["image"] = inst["image"]
        save_state(st)


def cmd_adopt(args):
    """Take over an instance launched on the website, so a session can run on it and terminate it."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    ssh_key = key_name()
    st = load_state()
    if st:
        cur = get_instance(st["id"])
        if not cur or cur.get("status") not in USABLE:
            STATE.unlink()
            st = None
    if args.id:
        iid = args.id
    elif st:
        iid = st["id"]
    else:
        live = [i for i in live_instances() if i.get("status") in USABLE]
        if not live:
            sys.exit("No running instance on the account. Launch one on the website first, "
                     "or run the session without --attach and let the script launch it.")
        if len(live) > 1:
            sys.exit("Several instances are running. Choose one:\n" + "\n".join("  " + describe(i) for i in live)
                     + "\nthen run: python3 infra/lambda/cloud.py adopt --id ID, and the session with --attach")
        iid = live[0]["id"]
    if st and st["id"] != iid:
        sys.exit(f"This project already has a running instance, {st['id']}. Attach to that one, "
                 "or terminate it first.")
    inst = get_instance(iid)
    if not inst or inst.get("status") not in USABLE:
        sys.exit(f"Instance {iid} is {(inst or {}).get('status', 'not found')}; there is nothing to attach to.")
    keys = inst.get("ssh_key_names") or []
    if keys and ssh_key not in keys:
        sys.exit(f"Instance {iid} was launched with the SSH key '{', '.join(keys)}', but {KEY_SHOWN} is "
                 f"'{ssh_key}' on your account, so SSH would be refused. Terminate it on the website and "
                 f"launch again, choosing '{ssh_key}'.")
    if not st:
        save_state({"id": iid, "type": name_of(inst.get("instance_type")), "region": name_of(inst.get("region")),
                    "price": price_of(inst), "ssh_key": ssh_key, "launched_at": time.time(), "attached": True})
    print(f"attached to {iid} ({name_of(inst.get('instance_type'))} in {name_of(inst.get('region'))}). "
          "It was launched on the website, so the cost shown here counts from now.", flush=True)
    wait_ready(iid, time.time())


def cmd_status(args):
    st = load_state()
    if not st:
        print("No instance recorded for this project.")
        live = live_instances()
        if live:
            print("Running on the account now, and billing:")
            for inst in live:
                print("  " + describe(inst))
            print("To run a session on one you launched on the website: session.sh N --attach")
        else:
            print("Nothing is running on the account, so nothing is billing.")
        return
    inst = get_instance(st["id"]) or {}
    hours = (time.time() - st["launched_at"]) / 3600
    since = " since attaching" if st.get("attached") else ""
    print(f"{st['id']}  {inst.get('status', 'gone')}  {inst.get('ip')}  {st['type']} in {st['region']}  "
          f"up {hours:.2f} h{since}  about ${hours * st.get('price', FALLBACK_PRICE):.2f} so far")


def cmd_list(args):
    rows = call("GET", "/instances").get("data") or []
    if not rows:
        print("No instances on the account. Nothing is billing.")
    for inst in rows:
        print(describe(inst))


def cmd_terminate(args):
    st = load_state()
    iid = args.id or (st or {}).get("id")
    if not iid:
        sys.exit("No instance recorded. Use 'cloud.py list', then 'cloud.py terminate --id ID'.")
    if not args.yes:
        answer = input(f"Terminate {iid}? Its disk is deleted for good. Type 'terminate' to confirm: ")
        if answer.strip() != "terminate":
            sys.exit("Cancelled.")
    res = call("POST", "/instance-operations/terminate", {"instance_ids": [iid]}, retry=False)
    done = [i.get("id") for i in res.get("data", {}).get("terminated_instances", [])]
    print(f"terminated: {', '.join(done) or iid}")
    if st and st.get("id") == iid:
        hours = (time.time() - st["launched_at"]) / 3600
        cost = hours * st.get("price", FALLBACK_PRICE)
        since = "  (from attach; add the minutes before it)" if st.get("attached") else ""
        with SESSIONS_LOG.open("a") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M')}  {iid}  {st['type']}  {hours:.2f} h  ${cost:.2f}{since}\n")
        STATE.unlink()
        print(f"this instance ran about {hours:.2f} h, about ${cost:.2f} before tax{since}")


def cmd_ssh_config(args):
    write_ssh_config(args.ip)


def main():
    ap = argparse.ArgumentParser(description="Lambda Cloud helper for the Caia PoC")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").set_defaults(fn=cmd_check)
    p = sub.add_parser("keys")
    p.add_argument("--add", metavar="NAME", help="register your key's public half under NAME")
    p.set_defaults(fn=cmd_keys)
    p = sub.add_parser("types")
    p.add_argument("--all", action="store_true", help="include multi-GPU types")
    p.set_defaults(fn=cmd_types)
    p = sub.add_parser("launch")
    p.add_argument("--type", action="append", help="instance type name; repeat for a preference order")
    p.add_argument("--region", help="only this region")
    p.add_argument("--wait-capacity", type=int, default=0, metavar="MIN",
                   help="keep checking for capacity for up to MIN minutes")
    p.add_argument("--allow-running", action="store_true",
                   help="launch even though another instance is running on the account")
    p.set_defaults(fn=cmd_launch)
    p = sub.add_parser("adopt")
    p.add_argument("--id", help="instance id (default: the only running instance)")
    p.set_defaults(fn=cmd_adopt)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    p = sub.add_parser("terminate")
    p.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    p.add_argument("--id", help="instance id (default: this project's instance)")
    p.set_defaults(fn=cmd_terminate)
    p = sub.add_parser("ssh-config")
    p.add_argument("ip")
    p.set_defaults(fn=cmd_ssh_config)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
