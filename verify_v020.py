"""Run from the extracted project with py -3.14 verify_v020.py (Windows)."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--current-env', action='store_true',
                        help='Use existing Python and dependencies without installation')
    parser.add_argument('--quick', action='store_true', help='100 synthetic cases and 4 scaling checks')
    parser.add_argument('--real', action='store_true', help='Also run the recorded real-data studies')
    parser.add_argument('--har', type=Path, help='Original UCI HAR training CSV')
    parser.add_argument('--mh', type=Path, help='Original MHEALTH CSV')
    args = parser.parse_args()
    if args.quick and args.real:
        parser.error("Use either --quick or --real.")
    if (args.har or args.mh) and not args.real:
        parser.error("Add --real to run the data studies.")
    if args.real:
        old = Path.home()/'Downloads'/'SplitShiftLab_v0.1.0_Prototype'/'splitshiftlab_mvp'/'out'
        har = (args.har or old/'uci_har'/'uci_har_official_train.csv').resolve()
        mh = (args.mh or old/'mhealth'/'mhealth_all_subjects.csv').resolve()
        from real_v020 import check_inputs
        check_inputs(har, mh)
    if sys.version_info < (3, 10):
        raise SystemExit("Use Python 3.10 or newer.")
    os.chdir(ROOT)
    if not (ROOT/'pyproject.toml').is_file():
        raise SystemExit('Extract the complete source ZIP before starting.')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out = ROOT/'out'/('v020_quick_' + stamp if args.quick else 'v020_validation_' + stamp)
    out.mkdir(parents=True)
    env = dict(os.environ, PYTHONUTF8='1', PYTHONNOUSERSITE='1',
               PYTEST_DISABLE_PLUGIN_AUTOLOAD='1', PYTHONPATH=str(ROOT/'src'))
    if args.current_env and os.environ.get('PYTHONPATH'):
        env['PYTHONPATH'] += os.pathsep + os.environ['PYTHONPATH']
    py = Path(sys.executable)
    def run(name, *argv):
        print(f'\n[{name}]', flush=True)
        with (out/(name+'.txt')).open('w', encoding='utf-8') as log:
            with subprocess.Popen([str(py), *map(str, argv)], env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, encoding='utf-8', errors='replace') as proc:
                for line in proc.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                if proc.wait():
                    raise SystemExit(f'Stopped at {name}. See {log.name} in {out}')
    print('Run directory:', out, flush=True)
    if not args.current_env:
        venv = ROOT/'.venv'
        exe = venv/('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        if not venv.exists():
            run('create_environment','-m','venv',venv)
        if not exe.is_file() or not (venv/'pyvenv.cfg').is_file():
            raise SystemExit('Incomplete .venv. Extract to a new empty folder.')
        py = exe
        run('install','-m','pip','install','-e','.[test]','pytest-cov','psutil', *(['ortools==9.15.6755'] if args.real else []))
        run('dependencies','-m','pip','check')
    run('version','-m','splitshiftlab','--version')
    if (out/'version.txt').read_text(encoding='utf-8').strip() != 'splitshiftlab 0.2.0':
        raise SystemExit('Unexpected software version. Check extracted source.')
    run('packages','-m','pip','list','--format=freeze','--disable-pip-version-check')
    run('tests','-m','pytest','-p','pytest_cov.plugin','-q','--cov=splitshiftlab','--cov-report=term-missing')
    run('synthetic','examples/validate_v020_correctness.py','--instances',100 if args.quick else 10000,
        '--seed',20261207,'--output',out/'oracle.json')
    run('scaling','scale_v020.py','--out',out,'--repeats',1 if args.quick else 5,
        *(['--quick'] if args.quick else []))
    run('mmd_smoke','mmd_v020.py','--smoke','--out',out)
    if args.real:
        run('boundaries','real_v020.py','--har',har,'--mh',mh,'--out',out/'boundaries')
        run('comparison','compare_v020.py','--har',har,'--mh',mh,'--out',out,'--repeats',5)
        run('har_mmd','mmd_v020.py','--har',har,'--out',out)
    sources = [ROOT/'real_v020.py', ROOT/'compare_v020.py', *sorted((ROOT/'src/splitshiftlab').glob('*.py')), *sorted((ROOT/'tests').glob('*.py')),
               ROOT/'verify_v020.py', ROOT/'scale_v020.py', ROOT/'examples/validate_v020_correctness.py',
               ROOT/'mmd_v020.py', ROOT/'pyproject.toml']
    data = dict(version='0.2.0', quick=args.quick, real=args.real, platform=platform.platform(),
                start_utc=stamp, source_sha256={p.relative_to(ROOT).as_posix():
                hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (out/'manifest.json').write_text(json.dumps(data,indent=2), encoding='utf-8')
    # Keep installation logs and the potentially identifying local paths on the machine.
    archive = out.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p.suffix!='.zip' and p.name not in {
                    'create_environment.txt','install.txt','comparison.txt','har_mmd.txt','scaling.txt','mmd_smoke.txt'}:
                z.write(p,p.relative_to(out))
    print('\nV0.2.0 CHECKS PASSED' if not args.quick else '\nQUICK CHECKS PASSED')
    print('Evidence ZIP:', archive)


if __name__ == '__main__':
    main()
