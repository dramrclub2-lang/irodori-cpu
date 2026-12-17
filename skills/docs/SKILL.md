---
name: docs
description: Keep irodori-cpu's README.md (Japanese), README.en.md and docs/ current, short and plain for the people who use it, most of whom run it on Muse through an agent. Covers which page holds what, when a change must update a page, how Japanese is written there, how numbers are given, and the check to run before committing. Use when a change alters what a user does or sees (a command, an option, the worker's protocol, a number, installing), when writing or rewriting a page, or when asked to update, fix, shorten or check the documentation (README を直す、ドキュメントを更新、docs に書く、説明を短く、日本語を直す). Not for AGENTS.md, code comments or the skills, which are for developers.
---

# The documentation

The pages are for the people who use irodori-cpu. Most of them run it on Muse's VM through an agent and are not
developers: they come with one question ("how do I make it speak in my voice?"), and the page answers it in a few
short sentences and a command they or their agent can copy. What only a developer needs goes into AGENTS.md, the code
or a skill.

## The pages

| Page | Holds |
|---|---|
| README.md | in Japanese: what irodori-cpu is, install, a quick start, Muse, the models, the commands, the headline numbers, the index of the pages, the licenses |
| README.en.md | README.md in English, section for section, with the same links, tables, commands and numbers |
| docs/options.md | every option of the commands and the requests, and how to choose a precision |
| docs/worker.md | the worker's protocol |
| docs/accuracy.md | the checks against the official implementation, the CER of each precision, how speed is measured |

A page that the README does not link does not exist for a reader. On one page a fact appears once, in the section that
owns it.

## Which page a change updates

| A change to | Updates |
|---|---|
| a command or its options | docs/options.md; README's Commands if the command is new |
| a request option, its range or its error | docs/options.md |
| the worker's protocol | docs/worker.md |
| install.sh, the release archive, `update` | README's Install, both languages |
| how it runs on Muse (threads, memory, what survives) | README's Muse section and `skills/irodori-cpu/SKILL.md` |
| a headline speed, memory or CER | README's Accuracy and speed and docs/accuracy.md, with its measurement in irodori-cpu-plan |

The commit that changes the behaviour updates its pages. No test checks the docs' wording.

## Japanese

README.md and docs/ are Japanese. Write them as a careful person writes to a friend who is not a programmer:

- Short sentences, a few 読点 each. Split a sentence that strings clauses together with 、して、して into two or three.
- Complete sentences in ordinary words. No 体言止め, no nouns made up or borrowed as metaphors, no office jargon, no
  abbreviations of the moment. A term that has a settled name stays in it: GGUF, voice file, worker, guidance, RTFx.
- Not translated from English: no phrase-for-phrase English structure. An English word that is the usual name stays
  English (prompt, Agent); one that has a common Japanese word gets it.
- A paragraph and a list item are each one line. GitHub shows a line break inside a paragraph as a space between
  Japanese words.
- No space between a number and the Japanese next to it (`1秒で2.2秒分`, `20文`, `2026年12月11日`), but a space
  around an English word, a code span and a number with an English unit (`4 vCPU`, `37.1 dB`, `3.1 GiB`).
- The same word is not repeated for everything; say what the thing does.

README.en.md is plain English with short sentences, and says the same as README.md.

## Numbers

- A number comes from a measurement recorded in irodori-cpu-plan, with its machine and date there. A page gives
  the machine in one phrase (GCP の c4d-highcpu-4) and the date once per table.
- Speed is RTFx, the seconds of speech made in one second, explained once per page. Memory in GiB, files in GB.
- A number is the current release's. When a change moves it, measure it again (speed-up skill) and replace it; a page
  never shows the previous value or what changed.
- Muse's own speed is given only once it is measured on Muse; until then the pages give the 1.5-CPU measurement.

## Before committing

1. Run `python3 skills/docs/scripts/check-docs.py`. It reports Japanese paragraphs broken over lines, spaces between
   numbers and Japanese, relative links and anchors that resolve to nothing, and a README.en.md whose sections, tables
   or code blocks differ in number from README.md's. `--fix` removes the spaces around numbers; join broken lines by
   hand.
2. Read the changed Japanese aloud once: a sentence you run out of breath on is too long.
3. The quick start's commands run as written against the current release.
