Most frequent errors on the motion-heavy classes.

## CLIP zero-shot

| True | Predicted | Clips |
|---|---|---|
| Shotput | ThrowDiscus | 37 |
| HammerThrow | ThrowDiscus | 26 |
| FrontCrawl | BreastStroke | 20 |
| JumpingJack | Lunges | 20 |
| BodyWeightSquats | Lunges | 19 |
| PushUps | WallPushups | 10 |
| HandstandPushups | HandstandWalking | 7 |
| Lunges | JumpRope | 7 |

## CLIP linear probe

| True | Predicted | Clips |
|---|---|---|
| FrontCrawl | BreastStroke | 13 |
| Shotput | BaseballPitch | 11 |
| JumpingJack | JumpRope | 9 |
| Shotput | HammerThrow | 7 |
| HandstandPushups | HandstandWalking | 6 |
| JumpingJack | BoxingPunchingBag | 6 |
| Shotput | ThrowDiscus | 6 |
| HammerThrow | ThrowDiscus | 5 |

## ViT-B from scratch

| True | Predicted | Clips |
|---|---|---|
| FrontCrawl | BreastStroke | 23 |
| Shotput | BaseballPitch | 12 |
| Shotput | SoccerPenalty | 11 |
| HammerThrow | BaseballPitch | 10 |
| ThrowDiscus | BaseballPitch | 10 |
| BodyWeightSquats | BenchPress | 9 |
| BodyWeightSquats | JumpRope | 8 |
| FrontCrawl | Billiards | 8 |

## VideoMAE K400, head only

| True | Predicted | Clips |
|---|---|---|
| JumpingJack | JumpRope | 10 |
| Shotput | Basketball | 7 |
| HammerThrow | ThrowDiscus | 5 |
| PushUps | PlayingFlute | 5 |
| Shotput | SumoWrestling | 5 |
| BodyWeightSquats | TrampolineJumping | 4 |
| FrontCrawl | BreastStroke | 4 |
| Lunges | Hammering | 4 |

## VideoMAE UCF, fine-tuned

| True | Predicted | Clips |
|---|---|---|
| Shotput | HammerThrow | 13 |
| FrontCrawl | BreastStroke | 12 |
| JumpingJack | JumpRope | 9 |
| ThrowDiscus | HammerThrow | 9 |
| Shotput | CricketShot | 7 |
| Shotput | FieldHockeyPenalty | 7 |
| Lunges | HandstandPushups | 6 |
| Lunges | TennisSwing | 5 |

## VideoMAE UCF, fine-tuned, 4x LR

| True | Predicted | Clips |
|---|---|---|
| FrontCrawl | BreastStroke | 13 |
| Shotput | BaseballPitch | 7 |
| Lunges | HandstandPushups | 6 |
| Lunges | TennisSwing | 6 |
| JumpingJack | JumpRope | 5 |
| PushUps | HandstandPushups | 4 |
| Shotput | CricketShot | 4 |
| FrontCrawl | YoYo | 1 |

## VideoMAE K400, fine-tuned

| True | Predicted | Clips |
|---|---|---|
| ThrowDiscus | HammerThrow | 17 |
| BreastStroke | FrontCrawl | 12 |
| Shotput | CricketShot | 8 |
| JumpingJack | JumpRope | 7 |
| Lunges | HandstandPushups | 6 |
| Shotput | FieldHockeyPenalty | 4 |
| FrontCrawl | BreastStroke | 3 |
| HandstandPushups | BodyWeightSquats | 3 |

## VideoMAE K400, fine-tuned, 4x LR

| True | Predicted | Clips |
|---|---|---|
| FrontCrawl | BreastStroke | 6 |
| Lunges | HandstandPushups | 6 |
| Shotput | BaseballPitch | 3 |
| HandstandPushups | BodyWeightSquats | 2 |
| JumpingJack | JumpRope | 2 |
| BodyWeightSquats | Lunges | 1 |
| FrontCrawl | PullUps | 1 |
| HammerThrow | CricketShot | 1 |

## VideoMAE UCF, authors' weights

| True | Predicted | Clips |
|---|---|---|
| FrontCrawl | BreastStroke | 7 |
| Shotput | BaseballPitch | 7 |
| Lunges | HandstandPushups | 6 |
| PushUps | PullUps | 4 |
| HammerThrow | Shotput | 2 |
| BreastStroke | FrontCrawl | 1 |
| FrontCrawl | HulaHoop | 1 |
| HandstandPushups | HandstandWalking | 1 |

