# editor

**editor**는 `shanghai`의 게임 에디터 애플리케이션 패키지입니다 (`src/editor/`).

## 구조

```text
src/editor/
├── __init__.py   # 공개 심볼 재노출 (__all__)
├── __main__.py   # python -m editor 진입점
└── app.py        # 에디터 진입 함수 구현
```

## 시작하기

### 환경 구성

[`pyproject.toml`](../../pyproject.toml)의 에디터 선택 의존성(`[project.optional-dependencies].editor`)을 포함해 설치합니다.

```bash
uv sync --extra editor
```

### 실행 방법

```bash
uv run --extra editor python -m editor
```

*(또는 활성화된 가상환경에서 `python -m editor`로 실행할 수 있습니다.)*

## 진입점

### `main() -> None`

`shanghai.do_something()`에서 전달받은 문자열을 콘솔에 출력합니다.

## 의존성

**editor**는 내부 `shanghai` 런타임 패키지에 의존하며, 다음과 같은 외부 라이브러리를 사용합니다.

| 라이브러리 | 사용 목적 |
| :--- | :--- |
| (없음) | (없음) |

## 모듈 경계

- `editor`는 `shanghai` 런타임 패키지에 단방향으로 의존합니다.
- 자세한 코딩 및 패키지 규칙은 [AGENTS.md](../../AGENTS.md)를 참고하세요.
