# shanghai

> **shanghai - 2D 및 3D 게임을 위한 오픈 소스 및 크로스 플랫폼 Python 게임 프레임워크**

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-package%20manager-DE5FE9?logo=uv&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-0078D6?logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)

[![Check Format](https://github.com/ASOBIBA-Works/shanghai/actions/workflows/check-format.yml/badge.svg?branch=develop)](https://github.com/ASOBIBA-Works/shanghai/actions/workflows/check-format.yml)
[![Check Lint](https://github.com/ASOBIBA-Works/shanghai/actions/workflows/check-lint.yml/badge.svg?branch=develop)](https://github.com/ASOBIBA-Works/shanghai/actions/workflows/check-lint.yml)
[![Check Types](https://github.com/ASOBIBA-Works/shanghai/actions/workflows/check-types.yml/badge.svg?branch=develop)](https://github.com/ASOBIBA-Works/shanghai/actions/workflows/check-types.yml)
[![Check Build](https://github.com/ASOBIBA-Works/shanghai/actions/workflows/check-build.yml/badge.svg?branch=develop)](https://github.com/ASOBIBA-Works/shanghai/actions/workflows/check-build.yml)

---

## 개요

**shanghai**는 2D 및 3D 게임 개발을 위해 설계된 오픈 소스 크로스 플랫폼 Python 게임 프레임워크 및 에디터 프로젝트입니다.

### 진행 상황

| 구분 | 진행 상황 |
| :--- | :--- |
| **Runtime** | 진행 중 |
| **Editor** | 진행 중 |

### 프로젝트 구조

```text
shanghai/
├── pyproject.toml        # 패키지 및 도구 설정 (ruff, pyright)
├── uv.lock               # 의존성 잠금 파일
├── docs/                 # 패키지별 문서 (runtime/, editor/)
└── src/
    ├── runtime/
    │   └── shanghai/     # 런타임 라이브러리 (import shanghai)
    └── editor/           # 에디터 패키지 (import editor)
```

### 지원 플랫폼

| 플랫폼 | 아키텍처 | 지원 상태 |
| :--- | :--- | :--- |
| **Windows** | `x64`, `ARM64` | 지원 예정 |
| **Linux** | `x64`, `ARM64` | 지원 예정 |
| **macOS** | `x64`, `ARM64` | 지원 예정 |

## 시작하기

### 개발 환경

| 항목 | 요구사항 |
| :--- | :--- |
| **Python** | 3.12 이상 (CPython) |
| **패키지 관리자** | `uv` |
| **아키텍처** | 64비트 (`x64`, `ARM64`) |

### 패키지 빌드

[`pyproject.toml`](pyproject.toml)을 기준으로 배포 패키지(`sdist`, `wheel`)를 빌드합니다. 빌드 결과물은 `dist/`에 생성됩니다.

```bash
uv build
```

## 문서

자세한 환경 구성, 사용 방식 및 의존성 정보는 `docs/` 아래 각 패키지의 README를 참고하세요.

| 문서 | 설명 |
| :--- | :--- |
| [docs/runtime/README.md](docs/runtime/README.md) | 게임 런타임 라이브러리(`src/runtime/`) 상세 안내 |
| [docs/editor/README.md](docs/editor/README.md) | 게임 에디터 애플리케이션(`src/editor/`) 상세 안내 |
| [AGENTS.md](AGENTS.md) | 개발 지침, 코딩 컨벤션 및 Git 워크플로 |

## 라이선스

**shanghai**는 MIT 라이선스를 준수합니다 - 자세한 내용은 [LICENSE](LICENSE) 파일을 참고하세요.
