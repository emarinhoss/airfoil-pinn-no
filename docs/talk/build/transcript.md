# Transcript

This file is generated from the presenter notes of the deck. Do not edit it.

## Slide 1: Learned surrogates for airflow around airfoils

*0:00 to 0:01*

Welcome. This talk covers a measured comparison of four ways to calculate airflow around airfoils. I show the accuracy, the cost, and one result that surprised me. A single row of padding in a neural network changed the answer by a large amount.

Every number in this talk comes from a record file of the study. If a record does not exist yet, the slide shows the word PENDING.

## Slide 2: The question

*0:01 to 0:03*

The question is simple. Which method gives a good flow answer for a new airfoil at low cost? SU2 is the reference. It solves the Euler equations on a grid.

The FNO and POD learn from SU2 results. The PINN learns from the equations only. It trains again for each new case.

All four methods use the same scorer and the same test cases. The next slide shows the data.

## Slide 3: The data

*0:03 to 0:05*

SU2 solved 1,084 cases on the training grid. The study requested 1,104 cases. 20 cases did not converge, so they stay out of the data.

SU2 also solved 75 test cases on a finer grid. This fine grid gives the truth for every method. All SU2 runs together used 111 hours of CPU time.

The test cases fall in three groups. 37 in-range cases are subcritical, with no supersonic flow. 24 in-range cases are supercritical, with shocks. 14 extrapolation cases lie outside the training range. All of them are supercritical.

## Slide 4: The scorer and the floor

*0:05 to 0:07*

One scorer measures every method. It uses one force integrator and one near-field error. The near-field error is the relative error of the flow state close to the airfoil.

A coarse SU2 solution also has an error. I call this error the floor. SU2 on the 256x97 grid scores 0.0080 in range on subcritical cases. It scores 0.0241 on supercritical cases and 0.0651 in extrapolation.

I show every error of a learned method as a multiple of the floor. A multiple of one means the method is as good as SU2 on the same grid.

## Slide 5: Predictions before results

*0:07 to 0:09*

Before any model ran, the study recorded three predictions. The table shows the outcomes.

The first prediction said SU2 beats the PINN on cost per case. It held on wall time, at 89 times. It did not hold on CPU time, at 170 times. SU2 wins by a wider margin than I predicted.

The second prediction held. The FNO breaks even after 1,126 new cases.

The third prediction held in part. Without the Kutta condition the lift is 84 % low. With the condition it is still 77 % low. The condition made little difference.

## Slide 6: Accuracy by method

*0:09 to 0:12*

The table shows the near-field error as a multiple of the floor. On subcritical cases the FNO at 256x97 scores 2.1 times the floor. POD scores 2.1 times. The two models are level.

On supercritical cases the FNO scores 1.6 times the floor. POD scores 6.1 times. Shocks move with the inputs here. A linear model handles this badly.

In extrapolation every method fails. The FNO scores 3.4 times the floor. POD scores 7.9 times.

The PINN scores 65 times the floor on subcritical cases. It scores 26 times on supercritical cases. It is not competitive.

Look at the two FNO rows at 256x97. With the old padding rule the FNO scored 5.3 times the floor on subcritical cases. On its own training grid it scores 1.3 times. That gap leads to the rest of the talk.

## Slide 7: Cost and break-even

*0:12 to 0:14*

Each new SU2 case costs 210 s of CPU time. The FNO costs 66 hours before it gives the first answer. The SU2 campaign for the training data is most of this cost: 64 hours.

After training, one FNO answer costs 0.054 s. The chart shows total cost against the number of new cases. The FNO line crosses the SU2 line after 1,126 new cases. POD crosses after 1,094.

For fewer new cases, run SU2. For many more, the FNO wins.

## Slide 8: Data efficiency

*0:14 to 0:16*

The table shows the in-range error against the number of training cases. With all training cases the FNO scores 1.8 times the floor. With the smallest set it scores 6.4 times.

POD scores 4.7 times the floor with all training cases. The FNO is better than POD at every size.

The error is still falling at the largest size. More data would help. The old padding rule used 17 rows. It scored 3.4 times the floor at the largest size.

## Slide 9: Where the PINN failed

*0:16 to 0:18*

The PINN is not competitive. Its near-field error is 65 times the floor on subcritical cases. It is 26 times on supercritical cases.

The PINN gives too little lift on 5 of 6 showcase cases. On one case the lift is 77 % low.

The first PINN used the Euler equations. It converged to a state of fluid at rest. I replaced it with a full-potential PINN.

A later stage rebuilt a published PINN with artificial viscosity. All four configurations failed the gate. They ended in a uniform flow field. The first one had a Cp error of 5.2 %.

## Slide 10: The resolution problem

*0:18 to 0:20*

The FNO trains on a coarse grid with 128x49 nodes. It answers on a finer grid with 256x97 nodes. The two answers should agree at the nodes that both grids share.

I call the difference the transfer error. On the validation cases it was 0.035 with the old design. The table of results shows the effect. The FNO lost accuracy on the fine grid.

A change of one padding row lowers the transfer error to 0.021. The next slides explain why.

## Slide 11: The padding row

*0:20 to 0:23*

The FNO adds zero rows to the radial direction before each Fourier transform. The old rule used 17 rows on the fine grid. I swept the row count on 3 trained models.

The transfer error has its lowest point at 16 rows. It rises on both sides. At 17 rows it is 0.036. At 16 rows it is 0.021.

Straight lines through the points on each side meet at 16.36 rows. The best row count lies between two whole numbers.

A network without training shows the same minimum, at 16.28 rows. So training does not create it. One Fourier layer is exact at 17 rows for a field that is smooth across the wrap. The error is 0.0000 there.

A real field does not have this property. A field that stops at the far-field row gives 0.0144 at 16 rows. It gives 0.0412 at 17 rows. I chose 16 rows.

## Slide 12: The drag offset

*0:23 to 0:26*

I define the drag offset as the drag on the fine grid. I subtract the drag of the same model on its own grid. On the test cases the median drag error is 15 counts with 17 rows. It is -17 counts with 16 rows.

The same models on their own grid have a median of -0.2 counts. With 16 rows the drag error is negative on 60 of 61 cases.

On the validation cases the offset changes by about 34 counts for each row. The chart shows a nearly straight line.

The line crosses zero at 16.53 rows on the validation cases. On the test cases it crosses at 16.52 rows. No whole row count reaches zero. The row count that matches the coarse-grid answer lies between two whole numbers.

## Slide 13: Where the change acts

*0:26 to 0:28*

The change from 16 to 17 rows acts mostly at the two edges. They hold 29 % of the wall nodes and 75 % of the change.

At the leading edge the drag changes by 35 counts. The total change is 33 counts. The other regions net a small opposite change. The wall pressure rises by up to 0.12 directly behind the stagnation point.

The change follows the radial pressure gradient of the network at the wall. R squared is 0.98. The wall pressure alone gives 0.15.

I think a longer Fourier transform shifts the field a little in the radial direction. I test this with a fit. The fitted shift for pressure is PENDING. R squared is PENDING. The spread between the four flow variables is PENDING.

Where a value shows PENDING, the record does not exist yet. I make no claim about it.

## Slide 14: What to take away

*0:28 to 0:30*

For many queries in a well-sampled range, the FNO is the better tool. It costs 0.054 s for each case after training. It repays its training after 1,126 new cases.

The FNO beats POD on shocks. It is level with POD on subcritical cases. A PINN is not competitive for a single forward case.

Test every change of resolution. A change of one padding row moved the transfer error from 0.035 to 0.021.

The table lists the likely questions and the slide that answers each one. I open a backup slide only when a question asks for it.

## Slide 15: Backup

This is the backup section. I open a slide here only when a question asks for it. The questions table on the last main slide lists the likely questions and the slide that answers each one.

## Slide 16: Two padding rules

*Backup*

The first rule pads a fixed share of the radial rows. The padded span then covers the same distance on every grid. This rule gives 16 rows on the fine grid.

The second rule keeps the Fourier period the same on every grid. It gives 17 rows. It makes one Fourier layer exact for a field that is smooth across the wrap.

Trained networks do not have such fields. They did better with the first rule. So the design went back to it. Training on the coarse grid uses the same number of rows with both rules. So I re-evaluated the trained models. I did not train them again.

## Slide 17: The Fourier layer

*Backup*

A Fourier layer transforms the field, multiplies a few low modes by learned weights, and transforms back. A pointwise linear path adds to the result.

Around the airfoil the field is periodic, so the transform is exact. In the radial direction the field is not periodic. The study adds zero rows to avoid a wrap from the outer boundary onto the wall.

## Slide 18: The near-field measure

*Backup*

The near-field error compares the state of a method with the state of the truth. It subtracts the free stream from both. This makes the error large only where the flow changes.

Each node counts with the area of its cell. The measure divides by the size of the true change. So a value of one means the error is as large as the flow disturbance itself.

## Slide 19: Seeds and loss B

*Backup*

The study trained the FNO with three seeds. In range on subcritical cases, the near-field error runs from 0.0161 to 0.0181.

Loss B adds a weight on the wall row. It gives 0.0568 on the same cases. Loss A gives 0.0169. Loss B stopped early, so I compare the runs as they ended.

## Slide 20: Shocks

*Backup*

The scorer finds the true shocks in the SU2 solution. It checks that each method places a shock near the true one. With 17 rows the FNO missed 2 of 27 shocks in range. With 16 rows it missed 0 of 27.

## Slide 21: Averaging two predictions

*Backup*

Forces are linear in the wall pressure. So the mean of the two predictions has the mean drag. The drag offset of the mean prediction is -0.9 counts.

The near-field error is worse than with 16 rows alone. The mean prediction gives 0.0206. The prediction with 16 rows gives 0.0124. So the average is not a fix.

## Slide 22: The stage five gate

*Backup*

Stage five rebuilt a published PINN on this study grid. The gate compares the result with SU2 on one validation case. No configuration passed.

The Cp error was 5.2 % for the first configuration. SU2 on the coarse grid scores 0.05 %. All four runs ended in a uniform flow field.

## Slide 23: Cost bases

*Backup*

The PINN trains on a GPU and then on a CPU. So the cost depends on the time basis.

On wall time the ratio to SU2 is 89 times. On CPU time it is 170 times. The per-phase rule gives 220 times. The table lists the costs of every method.
