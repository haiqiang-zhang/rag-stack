"""Resolve repository-file references outside the MkDocs source directory."""

import os
import re
import subprocess
from pathlib import Path
from urllib.parse import quote

from mkdocs.exceptions import PluginError


# Reference definitions stay relative in Markdown so GitHub follows the current branch.
REFERENCE = re.compile(r"^(\[repo-[\w-]+\]: )((?:\.\./)+[^\s]+)$", re.MULTILINE)


def checkout(root, default_url):
    if os.environ.get("GITHUB_REPOSITORY") and os.environ.get("GITHUB_SHA"):
        return f"https://github.com/{os.environ['GITHUB_REPOSITORY']}", os.environ["GITHUB_SHA"]

    # Offline local builds use the origin and commit of the checkout being documented.
    try:
        origin = subprocess.check_output(["git", "remote", "get-url", "origin"], cwd=root,
                                         text=True, stderr=subprocess.DEVNULL).strip()
        match = re.search(r"github\.com[:/]([\w.-]+/[\w.-]+)$", origin.removesuffix(".git"))
        if match:
            revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
            return f"https://github.com/{match[1]}", revision
    except (OSError, subprocess.CalledProcessError):
        pass
    return default_url.rstrip("/"), "main"


def on_page_markdown(markdown, *, page, config, **kwargs):
    if not REFERENCE.search(markdown):
        return markdown
    root = Path(config.docs_dir).resolve().parent
    source = Path(page.file.abs_src_path)
    repo_url, revision = checkout(root, config.repo_url)

    def resolve(match):
        target = (source.parent / match[2]).resolve()
        if not target.exists() or not target.is_relative_to(root):
            raise PluginError(f"{page.file.src_uri}: missing repository target {match[2]}")
        view = "tree" if target.is_dir() else "blob"
        return f"{match[1]}{repo_url}/{view}/{revision}/{quote(target.relative_to(root).as_posix())}"

    return REFERENCE.sub(resolve, markdown)
