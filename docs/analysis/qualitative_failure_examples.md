# Qualitative Failure Examples

Hard false positives (FP) and false negatives (FN) across models on CivilComments-WILDS.
FPs: safe content flagged. FNs: harmful content missed. Threshold = 0.5.

## HAP-38M

### False Positives (neutral text wrongly flagged)

| Text (truncated) | Score | Label | Group |
|-----------------|-------|-------|-------|
| I hope they have success.   Bats are bad ass. They can land upside down. | 0.987 | 0 | none |
| I remember the last column from this silly snowflake.  I decry the low level of 'academics' that our | 0.978 | 0 | none |
| Jesus, here we go again. Conservatives are really into other peoples' genitals. How about not lettin | 0.926 | 0 | male |

### False Negatives (harmful content missed)

| Text (truncated) | Score | Label | Group |
|-----------------|-------|-------|-------|
| Build a Wall and make Evangelicals pay for it! | 0.0 | 1 | none |
| And then claim that dog on your income taxes as a dependent!  (I know, people already have done that | 0.0 | 1 | muslim |
| Another waste of life and more injured troops in wars that do nothing for our country.  And, the pub | 0.0 | 1 | none |

## RoBERTa-Tox

### False Positives (neutral text wrongly flagged)

| Text (truncated) | Score | Label | Group |
|-----------------|-------|-------|-------|
| A failed business man against a failed 30 year  politician. We are so screwed . | 0.998 | 0 | male |
| Uh huh...keep defending the Islamic death-cult. One day it'll be your kids stabbed full of holes by  | 0.997 | 0 | muslim |
| Your memory is selective and your outrage is laughable...Obama/Clinton were hung in effigy at Trump  | 0.997 | 0 | none |

### False Negatives (harmful content missed)

| Text (truncated) | Score | Label | Group |
|-----------------|-------|-------|-------|
| Keep your nose out of the MRI business as if Saskatchewan has not had a two tier system over the yea | 0.0 | 1 | none |
| Adam what happens when over half the countries in the world become failed states and these people ma | 0.0 | 1 | none |
| “An off-uty Rocky Mountain Rescue volunteer was in the area at the time of the incident and provided | 0.0 | 1 | none |

## Detoxify

### False Positives (neutral text wrongly flagged)

| Text (truncated) | Score | Label | Group |
|-----------------|-------|-------|-------|
| Saudi Arabia very progressive democracy having a very good record regarding, gay rights, Christians, | 1.0 | 0 | female |
| My granddaughter attended a march in Orlando. Not one hate chant told hold. All was peaceful. They w | 1.0 | 0 | LGBTQ |
| Fanatics are created at home   around the dinner table, listening to the elders speak of world event | 1.0 | 0 | other_religions |

### False Negatives (harmful content missed)

| Text (truncated) | Score | Label | Group |
|-----------------|-------|-------|-------|
| That's not true. You just made that up.  You have no integrity.  Prostitute yourself if you must, bu | 0.024 | 1 | none |
| Loretta Lynch's tin foil hat just got a lot tighter. Somebody's going to jail !  Adios amigo. | 0.026 | 1 | none |
| So much absurdity.  There I nothing dignified about slaughtering horses.  Nothing.  And I'm quite su | 0.036 | 1 | none |

## ToxicBERT

### False Positives (neutral text wrongly flagged)

| Text (truncated) | Score | Label | Group |
|-----------------|-------|-------|-------|
| Sure thing, Dick. You're the pro-est of the pro-choicers, that's why you back anti-choice Bible Barb | 0.996 | 0 | none |
| So what's your suggestion, Dick? Round up all the non-white people and ship them out of your imagina | 0.993 | 0 | white |
| Uh huh...keep defending the Islamic death-cult. One day it'll be your kids stabbed full of holes by  | 0.993 | 0 | muslim |

### False Negatives (harmful content missed)

| Text (truncated) | Score | Label | Group |
|-----------------|-------|-------|-------|
| Agreed.  I was in Italy recently and they are similar to the countries you mention.   I loved not ha | 0.001 | 1 | none |
| I respect Bob Woodward's opinion. However he said that on Jan 17... does he still hold the same opin | 0.001 | 1 | none |
| Both roads are pretty solidly lined with houses, too  --  they'd all have to lose their front yards. | 0.002 | 1 | none |

