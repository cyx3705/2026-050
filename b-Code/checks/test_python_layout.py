"""DATA-058. Check offline command targets without importing GIS or starting builds."""
import ast
import os
import subprocess
import json
import runpy
import sys
import unittest
from unittest.mock import patch

from project_paths import CODE_ROOT, PROJECT_ROOT

MANIFEST = json.loads((PROJECT_ROOT / 'project.manifest.json').read_text('utf-8-sig'))
RUNNER = runpy.run_path(str(CODE_ROOT / '__main__.py'))


class PythonLayoutTests(unittest.TestCase):
    def test_cache_registry(self):
        core = os.environ.get('NOMOS_CORE_DIR', PROJECT_ROOT.parent / '2026-052-NomosCore')
        subprocess.run(['node', 'b-缓存库/tests/contract.mjs'], cwd=core, check=True,
                       env=dict(os.environ, NOMOS_DATA_PROJECT=str(PROJECT_ROOT)))

    def test_field_identity(self):
        core = os.environ.get('NOMOS_CORE_DIR', PROJECT_ROOT.parent / '2026-052-NomosCore')
        subprocess.run(['node', 'b-code-图引擎/tests/field-registry.mjs'], cwd=core, check=True,
                       env=dict(os.environ, NOMOS_DATA_PROJECT=str(PROJECT_ROOT)))

    def test_offline_tools(self):
        self.assertEqual(MANIFEST['paths']['pythonExecution'], 'offline-only')
        for package in ('legacy', 'migrations'):
            self.assertFalse((CODE_ROOT / package).exists())
        for name in ('prepareFrontline', 'tileGlobalGlobe', 'buildDemographicDisplay', 'migrateFieldStore'):
            with self.assertRaises(SystemExit), patch('runpy.run_module'):
                RUNNER['main']([name, '--help'])

    def test_commands(self):
        registered = dict(RUNNER['commands']())
        expected = {k for k, v in MANIFEST['commands'].items() if v and v.startswith('python ')}
        self.assertEqual(set(registered) | {'listPythonCommands'}, expected)
        for name, (module, _) in registered.items():
            with self.subTest(command=name), patch('runpy.run_module') as execute, patch.object(sys, 'argv', []):
                RUNNER['main']([name, '--help'])
                execute.assert_called_once_with(module, run_name='__main__', alter_sys=True)
                self.assertFalse(any(arg.startswith('<') for arg in sys.argv))

    def test_arguments(self):
        cases = [
            (['testStateChanges'], ['--check']),
            (['storage.field_store', 'check'], ['check']),
            (['restoreFieldObject', '--revision', 'abc'], ['restore', '--revision', 'abc']),
            (['indexOsmRegionTopology', 'test input'], ['--index-topology', 'test input']),
            (['buildPopulationDetail', '--from-dir', 'test input'], ['--from-dir', 'test input']),
        ]
        for args, expected in cases:
            with self.subTest(args=args), patch('runpy.run_module'), patch.object(sys, 'argv', []):
                RUNNER['main'](args)
                self.assertEqual(sys.argv[1:], expected)
        for name in ('../outside', 'indexOsmRegionTopology', 'restoreFieldObject'):
            with self.assertRaises(SystemExit):
                RUNNER['main']([name])

    def test_packages_and_imports(self):
        self.assertEqual({p.name for p in CODE_ROOT.glob('*.py')}, {'project_paths.py', '__main__.py'})
        packages = {(PROJECT_ROOT / p).name for p in MANIFEST['paths']['pythonPackages']}
        self.assertEqual(packages, {p.parent.name for p in CODE_ROOT.glob('*/__init__.py')})
        modules = {f'{p.parent.name}.{p.stem}' for p in CODE_ROOT.glob('*/*.py')}
        stems = {name.split('.')[1] for name in modules}
        for path in CODE_ROOT.rglob('*.py'):
            with self.subTest(path=path):
                if path.parent != CODE_ROOT:
                    self.assertIn(path.parent.name, packages)
                source = path.read_bytes()
                compile(source, str(path), 'exec')
                for node in ast.walk(ast.parse(source, str(path))):
                    if isinstance(node, ast.Import):
                        imports = [a.name for a in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.module in packages:
                        imports = [f'{node.module}.{a.name}' for a in node.names]
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        imports = [node.module]
                    else:
                        continue
                    for name in imports:
                        self.assertNotIn(name, stems, f'Unqualified import on line {node.lineno}')
                        if name.partition('.')[0] in packages and '.' in name:
                            self.assertIn(name, modules)


if __name__ == '__main__':
    unittest.main()
