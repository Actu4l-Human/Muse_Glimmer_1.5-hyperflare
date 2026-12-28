"""Print a systemd user unit for this checkout's prepared Hyperflare core."""

import argparse
import json

import stack


def command(path: str) -> str:
    # systemd rejects quotes and backslashes in executable names even after
    # unquoting. Pass those paths as a single argument and disable $ expansion.
    if any(char in path for char in "'\"\\$"):
        return ':/usr/bin/env ' + json.dumps(path, ensure_ascii=False)
    return f'"{path}"' if ' ' in path else path


def unit() -> str:
    title = stack.get()['title'].replace('%', '%%')
    root = str(stack.ROOT).replace('%', '%%')
    if not root.isprintable():
        raise ValueError('checkout path contains a control or non-printable character')
    # WorkingDirectory takes a literal path, not a quoted command word. Keep
    # a final space or backslash away from the unit file's line ending.
    directory = root + '/.' if root.endswith((' ', '\\')) else root
    return f"""[Unit]
Description={title} Hyperflare

[Service]
Type=simple
WorkingDirectory={directory}
Environment=PREPARE=0
Environment=HF_HUB_OFFLINE=1
Environment=FOREGROUND=1
ExecStart={command(root + '/start.sh')}
ExecStop={command(root + '/stop.sh')}
Restart=on-failure
RestartSec=5
TimeoutStopSec=35
UMask=0077
NoNewPrivileges=yes
PrivateTmp=yes

[Install]
WantedBy=default.target"""


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        print(unit())
    except (OSError, ValueError) as error:
        parser.error(str(error))
