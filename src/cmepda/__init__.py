
import pathlib
import subprocess

from ._version import __version__ as __base_version__



def _git_suffix() -> str:
    """If we are in a git repo, add the necessary information to the version string.

    This returns something like ``+gf0f18e6.dirty``.
    """
    # pylint: disable=broad-except
    kwargs = dict(cwd=pathlib.Path(__file__).parent, stderr=subprocess.DEVNULL)

    try:
        # Retrieve the git short SHA to append to the base version string.
        args = ["git", "rev-parse", "--short", "HEAD"]
        sha = subprocess.check_output(args, **kwargs).decode().strip()
        suffix = f"+g{sha}"

        # If there are uncommitted changes, append '.dirty'.
        args = ["git", "diff", "--quiet"]
        if subprocess.call(args, stdout=subprocess.DEVNULL, **kwargs) != 0:
            suffix = f"{suffix}.dirty"

        return suffix

    except Exception:
        return ""


__version__ = f"{__base_version__}{_git_suffix()}"
