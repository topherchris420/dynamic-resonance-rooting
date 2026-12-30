# A clear path for people with their own signals

Status: approved in conversation on 2026-12-29 ("Build for signal owners").

## Intent

A stranger who arrives with a recording should understand what DRR does within seconds, trust it, and run it on their own data. Today the home page opens on a slogan and an unexplained score, the CSV lab skips its significance test by default, and most real-data results are missing from the site.

The primary visitor has their own signals. Reviewers are served by the same pages, second.

## What changes

1. **The home page opens with an experiment.** Two traces ask "Which one moves first?" The visitor answers A, B or neither. The real engine analyzes the same samples, the later trace slides into line, and the page states the delay and how the link compared with 99 time-shifted copies. The planted answer and DRR's answer are both shown, including when DRR gets it wrong.
2. **Your own data is the next step.** The CSV lab picks out the signal columns, reads the sampling rate from a regular time column, and asks only when it cannot tell. The significance test is on. A plain-English answer comes first. Expert settings are folded away.
3. **An honest scoreboard.** Every test on data DRR did not generate is listed with its outcome and its saved numbers. The calibration charts move to their own page.
4. **One product.** The home page, CSV lab, evidence page and Two Signals share one look, one header, a menu that works on phones, and link previews. The films keep their own style and get a link from the home page.
5. **A shorter first command.** `drr-analyze file.csv` works on its own. Jupyter, Notebook and Seaborn become an optional extra.

## Rules for reading a file

The browser and the command line follow the same rules, and both say what they chose.

- A signal is a column where every value is a finite number, the values vary, and the values are not a perfectly straight line. Straight lines are counters or clocks.
- A time column supplies the rate when its name says seconds (`time_seconds`, `time (s)`, `seconds`), or when its name is a plain time word (`t`, `time`, `timestamp`) and its step is under 1. A plain `time` column that counts 0, 10, 20 could be milliseconds, so DRR asks.
- The rate is filled in only when the steps are regular by the existing tolerance (1e-4 relative plus 1e-9 s).
- No row is dropped, sorted, filled in or resampled. Nothing the user typed is overridden.
- The browser takes the first 8 signals, its existing limit, and says when it left some out.

## Not changing

The maths, the browser engine, the locked studies and every published result stay byte for byte as they are. Fully specified `drr-analyze` commands and `analyze_csv` calls keep their results. Files never leave the browser, and the CSV lab keeps its `connect-src 'none'` policy and stores nothing.

## Anti-goals

- Hiding a loss, or placing a win without its caveat. The hydraulic result carries the later finding that a stronger spectral baseline scored higher.
- Running an analysis the visitor did not ask for.
- Suggesting that moving first means causing.

## Approaches considered

- **Lead with an experiment, then the visitor's data (chosen).** Teaches the idea by doing it, and leads into the CSV lab.
- **Lead with the CSV drop zone.** Fastest for someone who already knows DRR, but asks a stranger for data before showing what they would get.
- **Lead with the scoreboard.** Best for reviewers. Declined in favour of signal owners.

## Calls made while designing

- The CSV lab still waits for a click before it analyzes, so the visitor can check the assumed rate first.
- The home page links to the CSV lab instead of accepting a file itself. Passing a file between pages would need browser storage, which the lab promises not to use.
- Fonts are served from the site. The lab's policy blocks outside hosts, and no page needs to call Google.
- Publishing a new PyPI release stays with the maintainer.

## Added while building

**A leader has to beat "no delay".** The engine searches delays of one sample or
more. In simulations, two slowly changing signals that moved at the same moment
passed its test almost every time, with either one ahead about equally often. A page
that says "a moves first" would mislead people there. The CSV lab now names a leader
only when the delayed match beats both the match with no delay and the best reverse
match by more than it varies between eight parts of the recording. Otherwise it says
that it cannot tell. The engine, scores, p-values and exports are unchanged, and
`tests/test_web_csv_answer.py` measures the rule. `drr-analyze` prints a reminder.
