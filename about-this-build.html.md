# About this build

This documentation was built on **2026-12-23 19:45 UTC** from commit 4c15b69 on branch main, for **newsmood 0.0.1** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 4c15b69d2929297680a7cd631be2c73f76971c3e |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/newsmood   |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/newsmood                                                           |
| Run          | 51421589141                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 4c15b69d2929297680a7cd631be2c73f76971c3e (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme pydata_sphinx_theme) |
| accent        | #006292                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

newsmood is not on PyPI.

## Reproduce

```bash
git clone https://github.com/thorwhalen/newsmood && cd newsmood
git checkout 4c15b69d2929297680a7cd631be2c73f76971c3e
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
