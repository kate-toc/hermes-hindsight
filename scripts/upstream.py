"""Check official Hermes provider releases; optionally prepare a standalone import."""

import argparse
import os
import re
import subprocess
import tempfile
import tomllib


SOURCE = 'https://github.com/hindsightai/hindsight'
PREFIX = 'refs/tags/integrations/hermes/'
PLUGIN = 'hindsight-integrations/hermes'


def git(*args, cwd=None, env=None):
    return subprocess.check_output(['git', *args], cwd=cwd, env=env, text=True).strip()


def version(tag):
    return tuple(map(int, tag[1:].split('.')))


def releases():
    lines = git('ls-remote', '--tags', SOURCE + '.git', PREFIX + 'v*')
    refs = {ref.removeprefix(PREFIX): sha for sha, ref in map(str.split, lines.splitlines())}
    # Prefer the peeled commit of annotated tags. Ignore prereleases and server tags.
    return {tag: refs.get(tag + '^{}', sha) for tag, sha in refs.items()
            if re.fullmatch(r'v[0-9]+\.[0-9]+\.[0-9]+', tag)}


def snapshot(repo, tag, sha):
    """Build the release tree using a disposable index, never checking out upstream code."""
    env = os.environ.copy()
    for name in git('rev-parse', '--local-env-vars').splitlines():
        env.pop(name, None)

    def source(*args):
        return git(*args, cwd=repo, env=env)

    source('init', '-q', '--bare')
    source('remote', 'add', 'source', SOURCE + '.git')
    source('fetch', '-q', '--depth=1', '--filter=blob:none', '--no-tags', 'source', PREFIX + tag)
    if source('rev-parse', 'FETCH_HEAD^{commit}') != sha:
        raise SystemExit(f'{tag} moved during fetch')
    subtree = source('rev-parse', f'{sha}:{PLUGIN}')
    project = tomllib.loads(source('show', f'{subtree}:pyproject.toml'))
    manifest = source('show', f'{subtree}:plugin.yaml')
    if project['project']['version'] != tag[1:] or not re.search(
            rf'''(?m)^version:[ \t]*["']?{re.escape(tag[1:])}["']?[ \t]*$''', manifest):
        raise SystemExit('Plugin version does not match the release tag')
    if source('ls-tree', subtree, '--', 'LICENSE'):
        raise SystemExit('Review the new component license before importing')
    source('read-tree', subtree)
    notice = source('rev-parse', f'{sha}:LICENSE')
    source('update-index', '--add', '--cacheinfo', f'100644,{notice},LICENSE')
    tree = source('write-tree')
    # Materialize every promised blob here; upload-pack may disable lazy fetching.
    subprocess.run(['git', 'pack-objects', '--revs', '--stdout'], cwd=repo, env=env,
                   input=f'{tree}\n'.encode(), stdout=subprocess.DEVNULL, check=True)
    return subtree, tree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', metavar='vX.Y.Z', help='verify current or create a local import branch')
    args = parser.parse_args()
    base = git('rev-parse', '--verify', 'refs/remotes/origin/upstream^{commit}')
    project = tomllib.loads(git('show', f'{base}:pyproject.toml'))
    current = 'v' + project['project']['version']
    tags = releases()
    if current not in tags:
        raise SystemExit(f'No official tag found for {current}')
    source = f'Source: {SOURCE}/tree/{tags[current]}/{PLUGIN}'
    if source not in git('log', '-1', '--format=%B', base).splitlines():
        raise SystemExit(f'{current} moved or origin/upstream lacks matching provenance')
    print(f'origin/upstream {current} ({tags[current]}); latest {max(tags, key=version)}')
    tag = args.prepare
    if tag is None:
        return
    if tag not in tags or version(tag) < version(current):
        parser.error('Select a current or newer stable Hermes plugin tag')
    sha = tags[tag]
    with tempfile.TemporaryDirectory() as repo:
        subtree, tree = snapshot(repo, tag, sha)
        print(f'{tag}: source {sha}, subtree {subtree}, standalone tree {tree}')
        if tag == current:
            if git('rev-parse', f'{base}^{{tree}}') != tree:
                raise SystemExit('Release tree differs from origin/upstream')
            print('Verified: already current for this tag')
            return
        # Transfer only the plugin tree and license, not the monorepo history or refs.
        git('fetch', '--no-tags', '--no-write-fetch-head', repo, tree)
    message = (f'Import Hindsight Hermes plugin {tag}\n\nSource: {SOURCE}/tree/{sha}/{PLUGIN}\n\n'
               f'Upstream subtree: {subtree}. Includes upstream LICENSE at the same revision.')
    commit = git('commit-tree', tree, '-p', base, '-m', message)
    branch = f'import/hermes-{tag}'
    git('branch', '--no-track', branch, commit)
    print(f'Created {branch} locally. Review with: git diff {base} {branch}')


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f'Git {exc.cmd[1]} failed (exit {exc.returncode})') from exc
