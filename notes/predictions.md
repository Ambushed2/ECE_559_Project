# Predictions — written 2026-11-22, 6:50 PM CT, before any p-sweep results

P4 (headline): The transition is between p = 0.9 and 0.95. At p = 0.8 and 0.9, minority inputs are confidently right at early exits (more minority training examples give better vehicle features), so the worst-group gain (confidence − random) ≈ 0. At p = 0.95, the digit's pull makes them unsure, giving a positive gain (already observed). At p = 0.99, gain ≈ 0: confidence routing behaves roughly like random exiting.

P1: No strong prediction on the size of the digit weight (beta_s / beta_l) or how it changes with p. I expect it to differ across exits.

P2: Counting the minority inputs whose vehicle evidence beats the digit's pull roughly matches observed minority accuracy, with the quality of the match varying by exit.
