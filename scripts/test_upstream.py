"""Exercise release tracking with local repositories only."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import upstream
else:
    import upstream


SCRIPT = Path(__file__).with_name('upstream.py').resolve()
SOURCE = 'https://github.com/hindsightai/hindsight.git'


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.repo = root / 'plugin'
        self.remote = root / 'source'
        self.env = os.environ.copy()
        for name in self.git(root, 'rev-parse', '--local-env-vars').splitlines():
            self.env.pop(name, None)
        self.env.update(GIT_ALLOW_PROTOCOL='file', GIT_CONFIG_NOSYSTEM='1',
                        GIT_CONFIG_GLOBAL=str(root / 'gitconfig'),
                        GIT_AUTHOR_NAME='hermes', GIT_COMMITTER_NAME='hermes',
                        GIT_AUTHOR_EMAIL='hermes@torkut.com', GIT_COMMITTER_EMAIL='hermes@torkut.com')
        for path in (self.repo, self.remote):
            path.mkdir()
            self.git(path, 'init', '-q', '-b', 'main')
            (path / 'LICENSE').write_text('Original notice')
        self.git(self.remote, 'config', 'uploadpack.allowFilter', 'true')
        self.git(self.repo, 'config', '--global', f'url.{self.remote.as_uri()}.insteadOf', SOURCE)
        self.plugin = self.remote / 'hindsight-integrations' / 'hermes'
        self.plugin.mkdir(parents=True)
        (self.remote / 'unrelated').write_text('Not a plugin file')
        for path in (self.plugin, self.repo):
            self.manifest(path, '2.0.0')
        self.release('2.0.0')
        sha = self.git(self.remote, 'rev-parse', 'HEAD')
        self.git(self.repo, 'add', '.')
        self.git(self.repo, 'commit', '-qm', f'Source: {SOURCE[:-4]}/tree/{sha}/hindsight-integrations/hermes')
        self.git(self.repo, 'update-ref', 'refs/remotes/origin/upstream', 'HEAD')
        (self.repo / 'plugin.yaml').write_text('local edits')

    def git(self, path, *args):
        return subprocess.check_output(['git', *args], cwd=path, env=self.env, text=True).strip()

    def manifest(self, path, version):
        (path / 'pyproject.toml').write_text(f'[project]\nversion = "{version}"\n')
        (path / 'plugin.yaml').write_text(f'name: hindsight\nversion: {version}\n')

    def release(self, version):
        self.manifest(self.plugin, version)
        self.git(self.remote, 'add', '.')
        self.git(self.remote, 'commit', '-qm', version)
        self.git(self.remote, 'tag', '-a', f'integrations/hermes/v{version}', '-m', version)

    def run_helper(self, *args, ok=True):
        result = subprocess.run([sys.executable, SCRIPT, *args], cwd=self.repo, env=self.env,
                                text=True, capture_output=True)
        self.assertEqual(result.returncode == 0, ok, result.stderr)
        return result.stdout + result.stderr

    def test_current_release_is_a_noop(self):
        self.git(self.remote, 'tag', 'v99.0.0')
        self.git(self.remote, 'tag', 'integrations/hermes/v3.0.0-rc1')
        before = self.git(self.repo, 'show-ref')
        self.assertIn('latest v2.0.0', self.run_helper())
        self.assertIn('already current', self.run_helper('--prepare', 'v2.0.0'))
        self.assertEqual(self.git(self.repo, 'show-ref'), before)

    def test_prepare_preserves_inherited_index(self):
        index = self.repo / '.git' / 'index'
        self.env['GIT_INDEX_FILE'] = str(index.resolve())
        self.git(self.repo, 'add', 'plugin.yaml')
        before = index.read_bytes()
        self.run_helper('--prepare', 'v2.0.0')
        self.assertEqual(index.read_bytes(), before)

    def test_snapshot_has_no_missing_objects_before_transfer(self):
        (self.plugin / 'data').mkdir()
        (self.plugin / 'data' / 'extra.txt').write_text('Only in the new release')
        self.release('2.1.0')
        sha = self.git(self.remote, 'rev-parse', 'HEAD')
        # Simulate Git writing a tree without checking promised blobs.
        git = upstream.git

        def lazy_git(command, *args, **kwargs):
            if command == 'write-tree':
                args = (*args, '--missing-ok')
            return git(command, *args, **kwargs)

        with TemporaryDirectory() as repo, patch.dict(os.environ, self.env, clear=True):
            with patch.object(upstream, 'git', lazy_git):
                _, tree = upstream.snapshot(repo, 'v2.1.0', sha)
            objects = self.git(repo, 'rev-list', '--objects', '--missing=print', tree)
            self.assertNotRegex(objects, r'(?m)^\?')

    def test_prepare_only_creates_a_review_branch(self):
        self.release('2.9.0')
        (self.remote / 'LICENSE').write_text('Updated notice')
        (self.plugin / 'provider.py').write_text('VERSION = "2.10.0"\n')
        self.release('2.10.0')
        self.assertIn('latest v2.10.0', self.run_helper())
        self.run_helper('--prepare', 'v2.10.0')
        branch = 'import/hermes-v2.10.0'
        self.assertEqual(self.git(self.repo, 'rev-parse', branch + '^'), self.git(self.repo, 'rev-parse', 'HEAD'))
        self.assertEqual(self.git(self.repo, 'ls-tree', '--name-only', branch).splitlines(),
                         ['LICENSE', 'plugin.yaml', 'provider.py', 'pyproject.toml'])
        self.assertEqual(self.git(self.repo, 'show', branch + ':provider.py'), 'VERSION = "2.10.0"')
        self.assertEqual(self.git(self.repo, 'show', branch + ':LICENSE'), 'Updated notice')
        self.assertEqual(self.git(self.repo, 'show', branch + ':plugin.yaml'), (self.plugin / 'plugin.yaml').read_text().strip())
        self.assertEqual(self.git(self.repo, 'rev-parse', 'origin/upstream'), self.git(self.repo, 'rev-parse', 'HEAD'))
        self.assertEqual((self.repo / 'plugin.yaml').read_text(), 'local edits')
        self.run_helper('--prepare', 'v2.10.0', ok=False)
        self.git(self.repo, 'update-ref', 'refs/remotes/origin/upstream', branch)
        self.assertIn('already current', self.run_helper('--prepare', 'v2.10.0'))
        self.run_helper('--prepare', 'v2.0.0', ok=False)

    def test_moved_tag_rejected(self):
        self.release('2.1.0')
        self.git(self.remote, 'tag', '-f', 'integrations/hermes/v2.0.0')
        self.assertIn('moved', self.run_helper(ok=False))


if __name__ == '__main__':
    unittest.main()
