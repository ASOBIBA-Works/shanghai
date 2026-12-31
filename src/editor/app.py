"""게임 에디터 애플리케이션의 진입 함수를 제공합니다."""

import argparse
from importlib.metadata import version

from shanghai import do_something


def main(argv: list[str] | None = None) -> None:
    """에디터 진입점을 실행하거나 버전 정보를 출력합니다.

    Args:
        argv: 명령줄 인자 목록, None이면 sys.argv를 사용
    """
    parser = argparse.ArgumentParser(prog="editor")
    parser.add_argument("--version", action="store_true", help="버전 정보를 출력합니다.")
    args = parser.parse_args(argv)

    if args.version:
        print(f"shanghai {version('shanghai')}")
        return

    print(do_something())
