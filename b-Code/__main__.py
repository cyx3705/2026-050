"""Run a NomosData command or a local Python module from the repository root."""
import json
import re
import runpy
import shlex
import sys
from contextlib import nullcontext

sys.dont_write_bytecode = True

from project_paths import CODE_ROOT, PROJECT_ROOT, field_api


def commands():
    manifest = json.loads((PROJECT_ROOT / 'project.manifest.json').read_text('utf-8-sig'))
    prefix = 'python -B -X utf8 b-Code '
    for name, line in manifest['commands'].items():
        if name != 'listPythonCommands' and line and line.startswith(prefix):
            module, *args = shlex.split(line.removeprefix(prefix))
            yield name, (module, args)


def main(args):
    registered = dict(commands())
    if not args or args[0] in ('-h', '--help', '--list', 'listPythonCommands'):
        print('python -B -X utf8 b-Code <命令名或包名.模块名> [参数]')
        print('示例  python -B -X utf8 b-Code testFieldStore')
        for name, (module, defaults) in sorted(registered.items(), key=lambda item: item[1][0]):
            print(f'{name:44} {module}', *defaults)
        return
    name, *extra = args
    module, flags = registered.get(name, (name, []))
    if not re.fullmatch(r'[a-z_]\w*\.[a-z_]\w*', module):
        raise SystemExit(f'未知命令 {name}，请用 --list 查看命令表')
    package, script = module.split('.')
    target = CODE_ROOT / package / (script + '.py')
    if script.startswith('_') or not target.is_file() or target.resolve().parent.parent != CODE_ROOT:
        raise SystemExit(f'找不到本仓模块 {module}')
    # A named command may require a path or a set of options. Never silently
    # fall through to a module's default build when its arguments are missing.
    defaults = []
    for token in flags:
        if token.startswith('<'):
            if not extra:
                raise SystemExit(f"命令需要参数  {name} {' '.join(flags)}")
            if defaults and defaults[-1].startswith('--') and extra[0].startswith('-'):
                defaults.pop()
            break
        defaults.append(token)
    build = (package not in ('checks', 'media') and module not in ('storage.field_store', 'storage.boundary_edit')
             and not {'--help', '-h'}.intersection(extra))
    lease = nullcontext()
    if build:
        from storage.field_sources import BUILD, DATA, cache
        from storage.field_store import FIELDS, check_pack_only
        check_pack_only(DATA)
        if '--check' not in (*defaults, *extra):
            lease = cache.job_lease(module)
    with lease:
        if build and '--check' not in (*defaults, *extra):
            for field in FIELDS:
                (BUILD/field).mkdir(parents=True, exist_ok=True)
        sys.argv = [str(target), *defaults, *extra]
        runpy.run_module(module, run_name='__main__', alter_sys=True)
        if build:
            check_pack_only(DATA)


if __name__ == '__main__':
    if not sys.argv[1:] or sys.argv[1] in ('--help', '-h', '--list', 'listPythonCommands'):
        main(sys.argv[1:])
    else:
        # Bind the fixture before importing any module-level compiler overlays.
        cache = field_api().cache
        args = sys.argv[1:]
        module, flags = dict(commands()).get(args[0],(args[0],[]))
        fixture = module.startswith('checks.test_') and '--stage' not in (*flags,*args[1:])
        with cache.tool_environment(), (cache.test_staging() if fixture else nullcontext()):
            main(args)
