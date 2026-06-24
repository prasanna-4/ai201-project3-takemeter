# TakeMeter — Auto-generated Eval Report Fragment
(paste the tables you need into README.md)

## Overall accuracy
| model | accuracy |
|---|---|
| Fine-tuned DistilBERT | 0.938 |
| Groq llama-3.3-70b zero-shot | 1.000 |

## Fine-tuned per-class
| label | precision | recall | f1 | support |
|---|---|---|---|---|
| analysis | 0.83 | 1.00 | 0.91 | 10 |
| hot_take | 1.00 | 0.80 | 0.89 | 10 |
| reaction | 1.00 | 1.00 | 1.00 | 12 |

## Baseline per-class
| label | precision | recall | f1 | support |
|---|---|---|---|---|
| analysis | 1.00 | 1.00 | 1.00 | 10 |
| hot_take | 1.00 | 1.00 | 1.00 | 10 |
| reaction | 1.00 | 1.00 | 1.00 | 12 |

## Confusion matrix (fine-tuned, rows=true)
| true \ pred | analysis | hot_take | reaction |
|---|---|---|---|
| **analysis** | 10 | 0 | 0 |
| **hot_take** | 2 | 8 | 0 |
| **reaction** | 0 | 0 | 12 |

## Sample classifications (first 5 test posts)
| predicted | confidence | text |
|---|---|---|
| hot_take | 0.45 | Individual quality always beats tactics. Barcelona proved that for a decade.… |
| reaction | 0.65 | My grandfather watched this club for 60 years and never saw them win the title. Last night… |
| reaction | 0.53 | That was the worst refereeing performance I've ever witnessed in 30 years of watching foot… |
| analysis | 0.60 | PSG's fundamental problem is that they've built a team optimized for individual moments ra… |
| reaction | 0.64 | New signing just posted his first photo in the kit. I genuinely cannot wait for next seaso… |

## Wrong predictions (up to 8 — analyze 3+ in README)
- **true=hot_take / pred=analysis** (conf 0.53): Five substitutes ruined the game. It completely removes the fatigue advantage and makes momentum swings meaningless.…
- **true=hot_take / pred=analysis** (conf 0.45): Tactical flexibility is overrated. The best teams in history won by being rigid and excellent at one system.…
