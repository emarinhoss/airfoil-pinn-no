# Podcast script

This file is generated from the podcast source. Do not edit it.

Two voices: the HOST asks, the PRESENTER answers. About 9 minutes.

**HOST:** What did this study set out to do?

**PRESENTER:** I compared four ways to calculate airflow around airfoils. SU2 gives the reference answer.

**PRESENTER:** A Fourier neural operator, a linear model and a physics-informed network try to match it. SU2 solved 1,100 training cases.

**HOST:** Did every SU2 case converge?

**PRESENTER:** No. The study requested 1,100 cases, and 20 did not converge.

**PRESENTER:** Those cases stay out of the data. I call them not converged because the solver stopped on its budget.

**HOST:** How do you score the methods?

**PRESENTER:** Every method gets the same scorer. I give each error as a multiple of the floor.

**PRESENTER:** The floor is the error of SU2 itself on the coarse grid. A multiple of 1.0 times means the method is as good as SU2 on that grid.

**HOST:** How big is the floor?

**PRESENTER:** In range on subcritical cases the floor is 0.0080. On supercritical cases it is 0.024.

**PRESENTER:** In extrapolation it is 0.065. SU2 itself loses accuracy when shocks appear.

**HOST:** How accurate is the neural operator?

**PRESENTER:** In range on subcritical cases it scores 2.1 times the floor. The linear model scores 2.1 times.

**PRESENTER:** The two models are level on these easy cases.

**HOST:** Where does the neural operator win?

**PRESENTER:** It wins on supercritical cases, where shocks move with the inputs. It scores 1.6 times the floor there.

**PRESENTER:** The linear model scores 6.1 times. A linear basis handles moving shocks badly.

**HOST:** How does the neural operator do on its own training grid?

**PRESENTER:** Well. On subcritical cases it scores 1.3 times the floor there.

**PRESENTER:** But that comparison uses a coarser grid. So I do not put it beside the floor without a warning.

**HOST:** What happens outside the training range?

**PRESENTER:** Every method fails there. The neural operator scores 3.4 times the floor.

**PRESENTER:** The linear model scores 7.9 times. No method reaches the floor.

**HOST:** What about the physics-informed network?

**PRESENTER:** It is not competitive. It scores 65 times the floor on subcritical cases.

**PRESENTER:** It gives too little lift on 5 of 6 showcase cases.

**HOST:** Why did that network fail?

**PRESENTER:** The first version used the Euler equations. It converged to a state of fluid at rest.

**PRESENTER:** A later rebuild of a published network failed its gate. The pressure error was 5.2 percent on the first configuration.

**HOST:** What does a new case cost?

**PRESENTER:** SU2 needs 210 s of CPU time for each case. The neural operator answers in 0.054 seconds.

**PRESENTER:** But the neural operator needs 66 hours of training first.

**HOST:** When does the neural operator pay off?

**PRESENTER:** It breaks even after 1,100 new cases. The linear model breaks even after 1,100.

**PRESENTER:** For fewer cases, run SU2. For many more, the neural operator wins.

**HOST:** Is the cost comparison fair to the physics-informed network?

**PRESENTER:** The cost depends on the time basis. On wall time it costs 89 times as much as SU2.

**PRESENTER:** On CPU time it costs 170 times as much. Either way, SU2 wins for one case.

**HOST:** How much training data does the neural operator need?

**PRESENTER:** With the largest training set it scores 1.8 times the floor. With the smallest set it scores 6.4 times.

**PRESENTER:** The error still falls at the largest size. More data would help.

**HOST:** Did your predictions hold?

**PRESENTER:** The second prediction held, at 1,100 cases. The first held on wall time only. The third held in part.

**PRESENTER:** Without the Kutta condition the lift is 84 percent low. With it, the lift is still 77 percent low.

**HOST:** What surprised you?

**PRESENTER:** A single padding row. With 17 rows the neural operator scored 5.3 times the floor on subcritical cases.

**PRESENTER:** With 16 rows it scores 2.1 times. I changed nothing else.

**HOST:** What is padding?

**PRESENTER:** The network adds zero rows in the radial direction before each Fourier transform. This stops a wrap from the outer boundary onto the wall.

**PRESENTER:** The transfer error between the coarse and the fine grid fell from 0.035 to 0.021.

**HOST:** Which padding rules did the design use?

**PRESENTER:** The first rule keeps the padded span the same on every grid. The second rule keeps the Fourier period the same.

**PRESENTER:** The second rule gave 17 rows on the fine grid. The first rule gives 16 rows.

**HOST:** Why did you change the rule?

**PRESENTER:** A single Fourier layer is exact with the second rule for a special field. The trained networks do not have that field.

**PRESENTER:** They did better with the first rule. The transfer error was 0.036 at the old row count and 0.021 at the new one.

**HOST:** Did you train the models again?

**PRESENTER:** No. Both rules use the same number of rows on the training grid. I only re-evaluated the trained models.

**PRESENTER:** The costs stay the same. The break-even stays at 1,100 cases.

**HOST:** Why does one row matter so much?

**PRESENTER:** The transfer error has a sharp minimum. The lowest point lies at 16 rows.

**PRESENTER:** Straight lines through both sides meet at 16.4 rows. So the best row count lies between two whole numbers.

**HOST:** Does the training create this minimum?

**PRESENTER:** No. A network without training shows the same minimum, at 16.3 rows.

**PRESENTER:** So the effect comes from the operator, not from the data.

**HOST:** What is the drag offset?

**PRESENTER:** I define it as the drag on the fine grid minus the drag on the coarse grid. The median drag error on the test cases was 15 counts with the old padding.

**PRESENTER:** It is -17 counts with the new padding. On the coarse grid it is -0.23 counts.

**HOST:** Can you remove the offset?

**PRESENTER:** No whole row count removes it. On the validation cases the offset crosses zero at 16.5 rows.

**PRESENTER:** Averaging two predictions removes the drag offset. But the near-field error rises from 0.012 to 0.021.

**HOST:** Where does the change act on the airfoil?

**PRESENTER:** At the leading and trailing edges. They hold 29 percent of the wall nodes and 75 percent of the change.

**PRESENTER:** The change follows the radial pressure gradient of the network at the wall.

**HOST:** Do you know why?

**PRESENTER:** Not fully. I test one idea: a small radial shift of the field. The fitted shift for pressure is PENDING.

**PRESENTER:** Where the record does not exist yet, I make no claim.

**HOST:** Are the results stable across seeds?

**PRESENTER:** Across three seeds the near-field error on subcritical cases runs from 0.016 to 0.018.

**PRESENTER:** The wall-weighted loss is worse. It gives 0.057 on the same cases.

**HOST:** Do the shocks stay sharp?

**PRESENTER:** With the old padding the neural operator missed 2 of 27 true shocks in range.

**PRESENTER:** With the new padding it misses 0 of 27.

**HOST:** What would you test next?

**PRESENTER:** I would test the idea of a radial shift. The record of the fit holds an R squared of PENDING, once it exists.

**PRESENTER:** I would also test a way to evaluate on the fine grid that needs no whole row count.

**HOST:** What should an engineer take away?

**PRESENTER:** Test every change of resolution. One padding row moved the transfer error from 0.035 to 0.021.

**PRESENTER:** For many queries in a sampled range, the neural operator repays its training after 1,100 cases. Every number here comes from a record.

## Sources

| Claim | Record |
|---|---|
| I compared four ways to calculate airflow around airfoils. SU2 gives the reference answer. | the outline of the talk |
| A Fourier neural operator, a linear model and a physics-informed network try to match it. SU2 solved 1,100 training cases. | the training campaign record |
| No. The study requested 1,100 cases, and 20 did not converge. | the training campaign record |
| Those cases stay out of the data. I call them not converged because the solver stopped on its budget. | the outline of the talk |
| Every method gets the same scorer. I give each error as a multiple of the floor. | the outline of the talk |
| The floor is the error of SU2 itself on the coarse grid. A multiple of 1.0 times means the method is as good as SU2 on that grid. | the head-to-head scores record |
| In range on subcritical cases the floor is 0.0080. On supercritical cases it is 0.024. | the head-to-head scores record |
| In extrapolation it is 0.065. SU2 itself loses accuracy when shocks appear. | the head-to-head scores record |
| In range on subcritical cases it scores 2.1 times the floor. The linear model scores 2.1 times. | the head-to-head scores record |
| The two models are level on these easy cases. | the outline of the talk |
| It wins on supercritical cases, where shocks move with the inputs. It scores 1.6 times the floor there. | the head-to-head scores record |
| The linear model scores 6.1 times. A linear basis handles moving shocks badly. | the head-to-head scores record |
| Well. On subcritical cases it scores 1.3 times the floor there. | the head-to-head scores record |
| But that comparison uses a coarser grid. So I do not put it beside the floor without a warning. | the outline of the talk |
| Every method fails there. The neural operator scores 3.4 times the floor. | the head-to-head scores record |
| The linear model scores 7.9 times. No method reaches the floor. | the head-to-head scores record |
| It is not competitive. It scores 65 times the floor on subcritical cases. | the head-to-head scores record |
| It gives too little lift on 5 of 6 showcase cases. | the head-to-head scores record |
| The first version used the Euler equations. It converged to a state of fluid at rest. | the outline of the talk |
| A later rebuild of a published network failed its gate. The pressure error was 5.2 percent on the first configuration. | the stage five gate record |
| SU2 needs 210 s of CPU time for each case. The neural operator answers in 0.054 seconds. | the cost record |
| But the neural operator needs 66 hours of training first. | the cost record |
| It breaks even after 1,100 new cases. The linear model breaks even after 1,100. | the cost record |
| For fewer cases, run SU2. For many more, the neural operator wins. | the outline of the talk |
| The cost depends on the time basis. On wall time it costs 89 times as much as SU2. | the cost record |
| On CPU time it costs 170 times as much. Either way, SU2 wins for one case. | the cost record |
| With the largest training set it scores 1.8 times the floor. With the smallest set it scores 6.4 times. | the rescored padding record, the head-to-head scores record |
| The error still falls at the largest size. More data would help. | the outline of the talk |
| The second prediction held, at 1,100 cases. The first held on wall time only. The third held in part. | the cost record |
| Without the Kutta condition the lift is 84 percent low. With it, the lift is still 77 percent low. | the head-to-head scores record |
| A single padding row. With 17 rows the neural operator scored 5.3 times the floor on subcritical cases. | the rescored padding record, the re-prediction record |
| With 16 rows it scores 2.1 times. I changed nothing else. | the re-prediction record, the head-to-head scores record |
| The network adds zero rows in the radial direction before each Fourier transform. This stops a wrap from the outer boundary onto the wall. | the outline of the talk |
| The transfer error between the coarse and the fine grid fell from 0.035 to 0.021. | the neural operator training record |
| The first rule keeps the padded span the same on every grid. The second rule keeps the Fourier period the same. | the outline of the talk |
| The second rule gave 17 rows on the fine grid. The first rule gives 16 rows. | the re-prediction record |
| A single Fourier layer is exact with the second rule for a special field. The trained networks do not have that field. | the outline of the talk |
| They did better with the first rule. The transfer error was 0.036 at the old row count and 0.021 at the new one. | the padding sweep record |
| No. Both rules use the same number of rows on the training grid. I only re-evaluated the trained models. | the outline of the talk |
| The costs stay the same. The break-even stays at 1,100 cases. | the cost record |
| The transfer error has a sharp minimum. The lowest point lies at 16 rows. | the padding sweep record |
| Straight lines through both sides meet at 16.4 rows. So the best row count lies between two whole numbers. | the padding sweep record |
| No. A network without training shows the same minimum, at 16.3 rows. | the one-layer and untrained network record |
| So the effect comes from the operator, not from the data. | the outline of the talk |
| I define it as the drag on the fine grid minus the drag on the coarse grid. The median drag error on the test cases was 15 counts with the old padding. | the test drag record |
| It is -17 counts with the new padding. On the coarse grid it is -0.23 counts. | the test drag record |
| No whole row count removes it. On the validation cases the offset crosses zero at 16.5 rows. | the drag offset record |
| Averaging two predictions removes the drag offset. But the near-field error rises from 0.012 to 0.021. | the drag offset record |
| At the leading and trailing edges. They hold 29 percent of the wall nodes and 75 percent of the change. | the edge location record |
| The change follows the radial pressure gradient of the network at the wall. | the outline of the talk |
| Not fully. I test one idea: a small radial shift of the field. The fitted shift for pressure is PENDING. | the edge location record |
| Where the record does not exist yet, I make no claim. | the outline of the talk |
| Across three seeds the near-field error on subcritical cases runs from 0.016 to 0.018. | the head-to-head scores record |
| The wall-weighted loss is worse. It gives 0.057 on the same cases. | the head-to-head scores record |
| With the old padding the neural operator missed 2 of 27 true shocks in range. | the rescored padding record |
| With the new padding it misses 0 of 27. | the head-to-head scores record |
| I would test the idea of a radial shift. The record of the fit holds an R squared of PENDING, once it exists. | the edge location record |
| I would also test a way to evaluate on the fine grid that needs no whole row count. | the outline of the talk |
| Test every change of resolution. One padding row moved the transfer error from 0.035 to 0.021. | the neural operator training record |
| For many queries in a sampled range, the neural operator repays its training after 1,100 cases. Every number here comes from a record. | the cost record |

## Rounding

| Spoken number | Exact value |
|---|---|
| 1,100 | 1084.0 |
| 1,100 | 1104.0 |
| 20 | 20.0 |
| 1.0 | 1.0 |
| 0.0080 | 0.00795311325269064 |
| 0.024 | 0.024132569458554687 |
| 0.065 | 0.06510597514882509 |
| 2.1 | 2.1214355869115056 |
| 2.1 | 2.1160026040707067 |
| 1.6 | 1.6185092738866387 |
| 6.1 | 6.059865964167943 |
| 1.3 | 1.278388995419157 |
| 3.4 | 3.4377627224897784 |
| 7.9 | 7.912269407266481 |
| 65 | 64.82058312748016 |
| 5.2 percent | 5.177390379722545 |
| 210 s | 209.8680205 |
| 0.054 seconds | 0.05359569026668494 |
| 66 hours | 65.62150997160843 |
| 1,100 | 1126.0 |
| 1,100 | 1094.0 |
| 89 | 88.54821032542098 |
| 170 | 173.74905714057243 |
| 1.8 | 1.787945692356611 |
| 6.4 | 6.4098666941329006 |
| 84 percent | 83.53858305331468 |
| 77 percent | 77.08221254313302 |
| 17 | 17.0 |
| 5.3 | 5.322841451721941 |
| 16 | 16.0 |
| 0.035 | 0.034766713110498636 |
| 0.021 | 0.020693374510989803 |
| 0.036 | 0.036044177109180064 |
| 0.021 | 0.020933288296334757 |
| 16.4 | 16.36365967939617 |
| 16.3 | 16.27919931922226 |
| 15 counts | 14.97571921635262 |
| -17 counts | -17.375886851901708 |
| -0.23 counts | -0.22875196678723547 |
| 16.5 | 16.534895758342252 |
| 0.012 | 0.012436089843004866 |
| 0.021 | 0.02062608584422333 |
| 29 percent | 28.90625 |
| 75 percent | 75.41059806984161 |
| PENDING | PENDING |
| 0.016 | 0.016115011464114766 |
| 0.018 | 0.018084329960404148 |
| 0.057 | 0.056784601472477256 |
| 2 of 27 | 2 |
| 0 of 27 | 0 |
