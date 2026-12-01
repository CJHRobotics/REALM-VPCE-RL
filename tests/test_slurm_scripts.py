"""Syntax-check the shell scripts AND the Python embedded in them.

Covers slurm/*.sh and container/*.sh -- both hold scripts that sbatch runs.

`bash -n` validates the shell and says nothing about a heredoc's contents,
because to bash a heredoc is just text. So a Python syntax error inside one
is invisible until the job runs it on the cluster -- which is exactly how a
broken preflight shipped and failed a submission instantly, after the shell
had passed every check I ran on it.

Every heredoc whose tag starts with PY is compiled here. Compiling does not
execute, so this is safe for blocks that import torch or talk to Webots.

    python3 tests/test_slurm_scripts.py
"""

import glob
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLURM = f'{REPO}/slurm'
# container/pull.sh is a job script too, as of 2026-11-30 -- it carries
# #SBATCH directives so the mksquashfs that converts the image runs on a
# node instead of the login node. It lives in container/ because every
# reference to it in container/README.md does, so the glob has to reach
# there or the submit-dir check below silently stops covering it.
CONTAINER = f'{REPO}/container'

# <<'TAG' ... TAG, quoted so the shell does no expansion. Only quoted
# heredocs are checked: an unquoted one has $VAR substituted before python
# ever sees it, so its pre-substitution text is not valid Python in general.
HEREDOC = re.compile(
    r"<<\s*'(?P<tag>PY\w*)'\s*\n(?P<body>.*?)^(?P=tag)\s*$",
    re.DOTALL | re.MULTILINE)


def scripts():
    return sorted(glob.glob(f'{SLURM}/*.sh')
                  + glob.glob(f'{CONTAINER}/*.sh'))


def test_shell_syntax():
    bad = []
    for path in scripts():
        r = subprocess.run(['bash', '-n', path], capture_output=True, text=True)
        if r.returncode != 0:
            bad.append(f'{os.path.basename(path)}: {r.stderr.strip()}')
    assert not bad, 'shell syntax errors:\n  ' + '\n  '.join(bad)
    return f'{len(scripts())} scripts pass bash -n'


def test_embedded_python_compiles():
    checked, bad = 0, []
    for path in scripts():
        src = open(path, encoding='utf-8').read()
        for m in HEREDOC.finditer(src):
            tag, body = m.group('tag'), m.group('body')
            # Line number of the heredoc body within the shell file, so a
            # failure points at the real place rather than at line 1.
            offset = src[:m.start('body')].count('\n')
            checked += 1
            try:
                compile(body, f'{os.path.basename(path)}:{tag}', 'exec')
            except SyntaxError as e:
                bad.append(f'{os.path.basename(path)} heredoc {tag} '
                           f'(file line ~{offset + (e.lineno or 0)}): {e.msg}')
    assert checked, 'no PY heredocs found; has the pattern drifted?'
    assert not bad, 'python syntax errors inside heredocs:\n  ' + \
                    '\n  '.join(bad)
    return f'{checked} embedded python blocks compile'


def test_every_script_is_executable_or_sourced():
    """A job script that is not executable still works via sbatch, but a
    login-node wrapper run as `bash x.sh` is easy to get wrong; flag the
    ones that advertise themselves as runnable."""
    missing = []
    for path in scripts():
        head = open(path, encoding='utf-8').readline()
        if head.startswith('#!') and not os.access(path, os.X_OK):
            missing.append(os.path.basename(path))
    assert not missing, f'shebang but not executable: {missing}'
    return f'{len(scripts())} scripts have consistent exec bits'


def test_sbatch_scripts_find_the_repo_from_the_submit_dir():
    """A #SBATCH script must resolve REPO_DIR from SLURM_SUBMIT_DIR.

    sbatch COPIES the script to /var/spool/slurmd/job<N>/slurm_script and
    runs it from there, so BASH_SOURCE[0] points into the spool and
    "$(dirname)/.." lands on /var/spool/slurmd. A script that trusts
    BASH_SOURCE alone passes `bash -n`, passes `bash slurm/<it>.sh` by hand,
    and then dies under sbatch on the first line that reads a repo file.

    Which is what job 649004 did: gl_probe.sh went looking for
    /var/spool/slurmd/slurm/_webots_env.sh. The other five job scripts all
    had it right, so the only thing missing was something that checks.
    """
    # A DIRECTIVE, which is #SBATCH at the start of a line -- not a mention
    # of one in prose. _webots_env.sh explains why the header string cannot
    # be a variable, quotes `#SBATCH` doing it, and is sourced rather than
    # submitted; an unanchored search called that a job script and failed it.
    bad = []
    for path in scripts():
        text = open(path).read()
        if not re.search(r'^#SBATCH\s', text, re.MULTILINE):
            continue                    # sourced, or a login-node submitter
        if 'SLURM_SUBMIT_DIR' not in text:
            bad.append(os.path.basename(path))
    assert not bad, ('no SLURM_SUBMIT_DIR fallback in: ' + ', '.join(bad)
                     + ' -- these break under sbatch but not under bash')
    n = sum(1 for p in scripts()
            if re.search(r'^#SBATCH\s', open(p).read(), re.MULTILINE))
    return f'{n} sbatch scripts resolve the repo from the submit dir'


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    width = max(len(t.__name__) for t in tests)
    failed = 0
    for t in tests:
        try:
            print(f'  PASS  {t.__name__:<{width}}  {t()}')
        except Exception as exc:                            # noqa: BLE001
            failed += 1
            print(f'  FAIL  {t.__name__:<{width}}  {exc}')
    print(f'\n{len(tests) - failed}/{len(tests)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
