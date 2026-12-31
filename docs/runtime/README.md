# runtime

**runtime**은 `shanghai`의 게임 런타임 라이브러리 패키지입니다 (`src/runtime/shanghai/`).

## 구조

```text
src/runtime/shanghai/
├── __init__.py   # 공개 심볼 재노출 (__all__)
├── py.typed      # PEP 561 타입 정보 제공 마커 파일
└── runtime.py    # 기본 런타임 함수 구현
```

## 시작하기

### 환경 구성

[`pyproject.toml`](../../pyproject.toml)의 기본 의존성(`[project].dependencies`) 기준으로 설치합니다.

```bash
uv sync
```

### 사용 예시

```python
import shanghai

print(shanghai.do_something())
```

## 공개 API

### `do_something() -> str`

기본 빈 문자열(`""`)을 반환합니다.

## 의존성

**runtime**은 다음과 같은 외부 라이브러리를 사용합니다.

| 라이브러리 | 사용 목적 |
| :--- | :--- |
| [pyGLFW](https://github.com/FlorianRhiem/pyGLFW) | GLFW 기반의 다중 플랫폼 창 및 입력 |
| [wgpu-py](https://github.com/pygfx/wgpu-py) | wgpu 기반의 다중 플랫폼 GPU 렌더링 및 컴퓨트 |

## 모듈 경계

- `runtime`(`shanghai`)은 `editor` 패키지나 에디터 전용 UI 의존성을 임포트하지 않습니다.
- 자세한 코딩 및 패키지 규칙은 [AGENTS.md](../../AGENTS.md)를 참고하세요.
