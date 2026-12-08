# Talk outline: learned surrogates for airflow around airfoils

This file is the only file a person edits. The build reads it and makes the deck, the transcript,
the podcast script and the study guide. Do not edit any file in the build folder.

## Conventions

- **Numbering.** Slide 1 is the title slide. The main slides follow. One divider slide with the word
  "Backup" follows the last main slide, and it takes the next number. The backup slides come after
  it. A slide shows its number only. It never shows a label.
- **Headings.** A main slide has the heading `### N. Title (start, minutes)`. The start time counts
  from the start of the talk. Backup slides come after the `## Backup` heading and have no timing.
- **Fields.** Each slide has a Message (one sentence, shown as the subtitle), a Body, and Presenter
  notes.
- **Body markup.** A line that starts with `- ` is a bullet. `[table: name]`, `[figure: name]` and
  `[equation: name]` place a table, a figure or an equation that the build draws from the records.
  A line that starts with `Q:` is a question row, written `Q: question => Slide title`. A line that
  starts with `Source:` names the source of the numbers in words. It does not appear on the slide.
- **Placeholders.** `{name}` gives a value from the records, as the slide shows it. `{name:say}`
  gives the same value at speaking precision. `{slide:Slide title}` gives that slide's number. No
  digit appears in a body or a note, except in a grid size such as 256x97. The build fails if a
  placeholder has no definition.
- **PENDING.** A value whose record does not exist yet shows the word PENDING, with no number.
- **Notes.** Notes use ASD-STE100 Simplified Technical English. One sentence holds at most 20 words.
  One paragraph holds at most 6 sentences. Use active voice. Use the same word for the same thing.
  Write "calculate", never "compute". Say "not converged" for a solver run that stopped on its
  budget. Never use the word that means a run with non-finite values.
- **Names.** No slide, note, figure or script names a person, an address, a file, a folder, a case
  or a module. The build checks this.

## Main

### 1. Learned surrogates for airflow around airfoils (0:00, 1 min)

**Message:** Four methods, one scorer, and one padding row that matters.

**Body:**
- A measured comparison of SU2, a Fourier neural operator, a linear model and a physics-informed
  network
- Steady two-dimensional flow around NACA four-digit airfoils
Source: The status line counts the record files that exist.

**Presenter notes:**
Welcome. This talk covers a measured comparison of four ways to calculate airflow around airfoils. I
show the accuracy, the cost, and one result that surprised me. A single row of padding in a neural
network changed the answer by a large amount.

Every number in this talk comes from a record file of the study. If a record does not exist yet, the
slide shows the word PENDING.

### 2. The question (0:01, 2 min)

**Message:** Which method gives a good flow answer for a new airfoil at the lowest cost?

**Body:**
- SU2: a flow solver. It gives the reference answer.
- FNO: a Fourier neural operator. It learns from SU2 results.
- POD: a linear model. It learns from the same results.
- PINN: a network that learns from the equations alone. It trains again for every new case.
Source: The descriptions come from the design document of the study.

**Presenter notes:**
The question is simple. Which method gives a good flow answer for a new airfoil at low cost? SU2 is
the reference. It solves the Euler equations on a grid.

The FNO and POD learn from SU2 results. The PINN learns from the equations only. It trains again for
each new case.

All four methods use the same scorer and the same test cases. The next slide shows the data.

### 3. The data (0:03, 2 min)

**Message:** SU2 results give the training data, the test data and the reference.

**Body:**
- {n_cases_train} cases solved on the 256x97 grid, from {n_cases_requested} requested
- {n_cases_not_converged} cases not converged, and kept out of the data
- {n_cases_fine} test cases solved on the finer 512x193 grid, which gives the truth
- Test cases: {n_test_sub} subcritical and {n_test_sup} supercritical in range, {n_test_ext} in
  extrapolation
- All SU2 runs together: {campaign_cpu_hours} of CPU time
Source: The campaign records of the SU2 runs and the scorer records.

**Presenter notes:**
SU2 solved {n_cases_train} cases on the training grid. The study requested {n_cases_requested}
cases. {n_cases_not_converged} cases did not converge, so they stay out of the data.

SU2 also solved {n_cases_fine} test cases on a finer grid. This fine grid gives the truth for every
method. All SU2 runs together used {campaign_cpu_hours} of CPU time.

The test cases fall in three groups. {n_test_sub} in-range cases are subcritical, with no supersonic
flow. {n_test_sup} in-range cases are supercritical, with shocks. {n_test_ext} extrapolation cases
lie outside the training range. All of them are supercritical.

### 4. The scorer and the floor (0:05, 2 min)

**Message:** Every method gets the same error measure, beside the error of SU2 itself.

**Body:**
- Near-field error: the relative error of the flow state close to the airfoil
- The floor: SU2 on the 256x97 grid, scored against SU2 on the 512x193 grid
- Floor, in range, subcritical: {floor_nf_sub}
- Floor, in range, supercritical: {floor_nf_sup}
- Floor, extrapolation: {floor_nf_ext}
Source: The scorer records of the head-to-head stage.

**Presenter notes:**
One scorer measures every method. It uses one force integrator and one near-field error. The near-field
error is the relative error of the flow state close to the airfoil.

A coarse SU2 solution also has an error. I call this error the floor. SU2 on the 256x97 grid scores
{floor_nf_sub} in range on subcritical cases. It scores {floor_nf_sup} on supercritical cases and
{floor_nf_ext} in extrapolation.

I show every error of a learned method as a multiple of the floor. A multiple of one means the method
is as good as SU2 on the same grid.

### 5. Predictions before results (0:07, 2 min)

**Message:** The study wrote three predictions before any model ran.

**Body:**
[table: predictions]
Source: The cost records and the scorer records. The predictions come from the findings record.

**Presenter notes:**
Before any model ran, the study recorded three predictions. The table shows the outcomes.

The first prediction said SU2 beats the PINN on cost per case. It held on wall time, at
{pinn_ratio_wall:say} times. It did not hold on CPU time, at {pinn_ratio_cpu:say} times. SU2 wins by a
wider margin than I predicted.

The second prediction held. The FNO breaks even after {be_fno} new cases.

The third prediction held in part. Without the Kutta condition the lift is {lift_low_nokutta} low. With
the condition it is still {lift_low_pure} low. The condition made little difference.

### 6. Accuracy by method (0:09, 3 min)

**Message:** In range the FNO is close to POD on easy cases and far ahead on shocks.

**Body:**
[table: main_results]
Source: The scorer records. Each cell is the near-field error divided by the floor.

**Presenter notes:**
The table shows the near-field error as a multiple of the floor. On subcritical cases the FNO at
256x97 scores {fno_r_sub:say} times the floor. POD scores {pod_r_sub:say} times. The two models are
level.

On supercritical cases the FNO scores {fno_r_sup:say} times the floor. POD scores {pod_r_sup:say} times.
Shocks move with the inputs here. A linear model handles this badly.

In extrapolation every method fails. The FNO scores {fno_r_ext:say} times the floor. POD scores
{pod_r_ext:say} times.

The PINN scores {pinn_r_sub:say} times the floor on subcritical cases. It scores {pinn_r_sup:say} times
on supercritical cases. It is not competitive.

Look at the two FNO rows at 256x97. With the old padding rule the FNO scored {fno17_r_sub:say} times the
floor on subcritical cases. On its own training grid it scores {fno128_r_sub:say} times. That gap
leads to the rest of the talk.

### 7. Cost and break-even (0:12, 2 min)

**Message:** The FNO repays its training only after about as many new cases as its campaign.

**Body:**
- SU2: {su2_case_cpu_s} of CPU time for each new case
- FNO: {fno_fixed_hours} before the first answer, then {fno_query_s} for each case
- Break-even: FNO after {be_fno} new cases, POD after {be_pod}
[equation: break_even]
[figure: break_even]
Source: The cost records of the head-to-head stage.

**Presenter notes:**
Each new SU2 case costs {su2_case_cpu_s} of CPU time. The FNO costs {fno_fixed_hours} before it gives
the first answer. The SU2 campaign for the training data is most of this cost: {campaign_896_hours}.

After training, one FNO answer costs {fno_query_s}. The chart shows total cost against the number of
new cases. The FNO line crosses the SU2 line after {be_fno} new cases. POD crosses after {be_pod}.

For fewer new cases, run SU2. For many more, the FNO wins.

### 8. Data efficiency (0:14, 2 min)

**Message:** More training cases keep lowering the FNO error, and no method reaches the floor.

**Body:**
[table: data_efficiency]
[figure: data_efficiency]
Source: The scorer records. Each cell is the in-range near-field error divided by the floor.

**Presenter notes:**
The table shows the in-range error against the number of training cases. With all training cases the
FNO scores {de_fno_x_896:say} times the floor. With the smallest set it scores {de_fno_x_64:say}
times.

POD scores {de_pod_x_896:say} times the floor with all training cases. The FNO is better than POD at
every size.

The error is still falling at the largest size. More data would help. The old padding rule used
{rows_before} rows. It scored {de_fno17_x_896:say} times the floor at the largest size.

### 9. Where the PINN failed (0:16, 2 min)

**Message:** The PINN lost lift on most cases, and the stage five rebuild did not pass its gate.

**Body:**
- Near-field error: {pinn_r_sub} the floor on subcritical cases, {pinn_r_sup} on supercritical cases
- Lift too low on {pinn_cases_lift_low} showcase cases
- Without the Kutta condition: lift {lift_low_nokutta} low. With it: {lift_low_pure} low.
- The first PINN, built on the Euler equations, converged to fluid at rest
- Stage five: all four configurations failed the gate; the first one had a Cp error of {gate_cp_T1}
Source: The scorer records, the gate record, and the findings record for the Euler PINN.

**Presenter notes:**
The PINN is not competitive. Its near-field error is {pinn_r_sub:say} times the floor on subcritical
cases. It is {pinn_r_sup:say} times on supercritical cases.

The PINN gives too little lift on {pinn_cases_lift_low} showcase cases. On one case the lift is
{lift_low_pure} low.

The first PINN used the Euler equations. It converged to a state of fluid at rest. I replaced it with
a full-potential PINN.

A later stage rebuilt a published PINN with artificial viscosity. All four configurations failed the
gate. They ended in a uniform flow field. The first one had a Cp error of {gate_cp_T1}.

### 10. The resolution problem (0:18, 2 min)

**Message:** The FNO trains on a coarse grid and loses accuracy when it answers on a fine grid.

**Body:**
- Training grid: 128x49. Answer grid: 256x97.
- Transfer error: the difference between the two answers at the shared nodes
- With {rows_before} padding rows: {transfer17}. With {rows_now} padding rows: {transfer16}.
[equation: transfer_error]
Source: The validation records of the neural operator stage.

**Presenter notes:**
The FNO trains on a coarse grid with 128x49 nodes. It answers on a finer grid with 256x97 nodes. The two
answers should agree at the nodes that both grids share.

I call the difference the transfer error. On the validation cases it was {transfer17} with the old
design. The table of results shows the effect. The FNO lost accuracy on the fine grid.

A change of one padding row lowers the transfer error to {transfer16}. The next slides explain why.

### 11. The padding row (0:20, 3 min)

**Message:** The transfer error has a sharp minimum between the old and the new row count.

**Body:**
[table: padding_rows]
[figure: transfer_rows]
Source: The padding sweep records, and the records of one layer and an untrained network.

**Presenter notes:**
The FNO adds zero rows to the radial direction before each Fourier transform. The old rule used
{rows_before} rows on the fine grid. I swept the row count on {sweep_n_models} trained models.

The transfer error has its lowest point at {sweep_min_rows} rows. It rises on both sides. At {rows_before}
rows it is {sweep_transfer_17}. At {rows_now} rows it is {sweep_transfer_16}.

Straight lines through the points on each side meet at {sweep_vertex} rows. The best row count lies
between two whole numbers.

A network without training shows the same minimum, at {untrained_vertex} rows. So training does not create
it. One Fourier layer is exact at {rows_before} rows for a field that is smooth across the wrap. The
error is {layer_wrap_17} there.

A real field does not have this property. A field that stops at the far-field row gives {layer_const_16}
at {rows_now} rows. It gives {layer_const_17} at {rows_before} rows. I chose {rows_now} rows.

### 12. The drag offset (0:23, 3 min)

**Message:** One padding row moves the drag of the FNO from high to low.

**Body:**
[table: drag_medians]
[equation: drag_offset]
[figure: drag_rows]
Source: The head-to-head scores and the validation records of the drag study.

**Presenter notes:**
I define the drag offset as the drag on the fine grid. I subtract the drag of the same model on its
own grid. On the test cases the median drag error is {drag_med_17} with {rows_before} rows. It is
{drag_med_16} with {rows_now} rows.

The same models on their own grid have a median of {drag_med_128}. With {rows_now} rows the drag error is
negative on {drag_neg_16} cases.

On the validation cases the offset changes by about {drag_slope_val} for each row. The chart shows a
nearly straight line.

The line crosses zero at {cross_val} rows on the validation cases. On the test cases it crosses at
{cross_test} rows. No whole row count reaches zero. The row count that matches the coarse-grid answer
lies between two whole numbers.

### 13. Where the change acts (0:26, 2 min)

**Message:** The padding row changes the pressure at the leading and trailing edges.

**Body:**
- The edge regions hold {ends_nodes} of the wall nodes and {ends_share} of the change
- Drag change from the new row count: {le_drag} at the leading edge, {total_drag_change} in total
- Wall pressure rises by up to {le_cp_peak} behind the stagnation point
- R squared with the radial pressure gradient: {r2_radial_slope}. With the wall pressure itself:
  {r2_wall_cp}.
- Fitted shift, pressure, in rows: {shift_b_p}
[figure: wall_change]
Source: The location records of the drag study. The shift fit has not been recorded yet.

**Presenter notes:**
The change from {rows_now} to {rows_before} rows acts mostly at the two edges. They hold {ends_nodes} of
the wall nodes and {ends_share} of the change.

At the leading edge the drag changes by {le_drag}. The total change is {total_drag_change}. The other
regions net a small opposite change. The wall pressure rises by up to {le_cp_peak} directly behind the
stagnation point.

The change follows the radial pressure gradient of the network at the wall. R squared is
{r2_radial_slope}. The wall pressure alone gives {r2_wall_cp}.

I think a longer Fourier transform shifts the field a little in the radial direction. I test this with
a fit. The fitted shift for pressure is {shift_b_p}. R squared is {shift_r2_p}. The spread between the
four flow variables is {shift_spread}.

Where a value shows PENDING, the record does not exist yet. I make no claim about it.

### 14. What to take away (0:28, 2 min)

**Message:** For many queries in a sampled range the FNO wins, and a single padding row can break it.

**Body:**
- The FNO beats a per-case PINN on cost and on accuracy
- The FNO beats POD on shocks, and it is level with POD on subcritical cases
- Test every resolution change: {rows_before} rows gave a transfer error of {transfer17}, and {rows_now} rows gave {transfer16}
- Every result here comes from a record
Q: How does the FNO compare with POD? => Accuracy by method
Q: When does the FNO repay its training? => Cost and break-even
Q: How much data does the FNO need? => Data efficiency
Q: Why did the PINN fail? => Where the PINN failed
Q: Why does the FNO lose accuracy on the fine grid? => The resolution problem
Q: Why this row count? => The padding row
Q: What is the drag offset? => The drag offset
Q: Where does the padding act? => Where the change acts
Q: How did the padding rule change? => Two padding rules
Q: What did the stage five gate show? => The stage five gate
Source: The same records as the slides above.

**Presenter notes:**
For many queries in a well-sampled range, the FNO is the better tool. It costs {fno_query_s} for each
case after training. It repays its training after {be_fno} new cases.

The FNO beats POD on shocks. It is level with POD on subcritical cases. A PINN is not competitive
for a single forward case.

Test every change of resolution. A change of one padding row moved the transfer error from
{transfer17} to {transfer16}.

The table lists the likely questions and the slide that answers each one. I open a backup slide
only when a question asks for it.

## Backup

### 16. Two padding rules

**Message:** The design used two rules for the padding, and the trained networks prefer the first.

**Body:**
[equation: padding_rule]
[equation: period_rule]
- The first rule keeps the padded span the same on both grids
- The second rule keeps the Fourier period the same on both grids
- The second rule gave {rows_before} rows on the fine grid. The first gives {rows_now}.
Source: The re-prediction record and the findings record.

**Presenter notes:**
The first rule pads a fixed share of the radial rows. The padded span then covers the same distance on
every grid. This rule gives {rows_now} rows on the fine grid.

The second rule keeps the Fourier period the same on every grid. It gives {rows_before} rows. It makes
one Fourier layer exact for a field that is smooth across the wrap.

Trained networks do not have such fields. They did better with the first rule. So the design went back
to it. Training on the coarse grid uses the same number of rows with both rules. So I re-evaluated the
trained models. I did not train them again.

### 17. The Fourier layer

**Message:** Each layer multiplies a few Fourier modes by learned weights.

**Body:**
[equation: fourier_layer]
- The sum runs over the retained modes
- The radial direction needs zero padding before the transform
Source: The design document of the study.

**Presenter notes:**
A Fourier layer transforms the field, multiplies a few low modes by learned weights, and transforms
back. A pointwise linear path adds to the result.

Around the airfoil the field is periodic, so the transform is exact. In the radial direction the field
is not periodic. The study adds zero rows to avoid a wrap from the outer boundary onto the wall.

### 18. The near-field measure

**Message:** The near-field error weights the state error by the area of each cell.

**Body:**
[equation: near_field]
- The sum runs over the nodes close to the airfoil
- The free-stream state is the reference
Source: The scorer design in the study record.

**Presenter notes:**
The near-field error compares the state of a method with the state of the truth. It subtracts the free
stream from both. This makes the error large only where the flow changes.

Each node counts with the area of its cell. The measure divides by the size of the true change. So a
value of one means the error is as large as the flow disturbance itself.

### 19. Seeds and loss B

**Message:** The seed changes the error a little, and the wall-weighted loss is worse.

**Body:**
- Three seeds, in range, subcritical: from {seed_nf_min} to {seed_nf_max}
- Loss B, in range, subcritical: {lossb_nf_sub}. Loss A: {fno_nf_sub}.
Source: The scorer records.

**Presenter notes:**
The study trained the FNO with three seeds. In range on subcritical cases, the near-field error runs
from {seed_nf_min} to {seed_nf_max}.

Loss B adds a weight on the wall row. It gives {lossb_nf_sub} on the same cases. Loss A gives
{fno_nf_sub}. Loss B stopped early, so I compare the runs as they ended.

### 20. Shocks

**Message:** With the new padding the FNO misses no in-range shock.

**Body:**
- Old padding: {missed_17} true shocks missed
- New padding: {missed_16} true shocks missed
Source: The scorer records.

**Presenter notes:**
The scorer finds the true shocks in the SU2 solution. It checks that each method places a shock near the
true one. With {rows_before} rows the FNO missed {missed_17} shocks in range. With {rows_now} rows it
missed {missed_16}.

### 21. Averaging two predictions

**Message:** The mean of the two predictions removes the drag offset but not the error.

**Body:**
[table: averaging]
- Drag offset of the mean prediction: {avg_drag_offset}
Source: The validation records of the drag study.

**Presenter notes:**
Forces are linear in the wall pressure. So the mean of the two predictions has the mean drag. The
drag offset of the mean prediction is {avg_drag_offset}.

The near-field error is worse than with {rows_now} rows alone. The mean prediction gives {avg_nf_sub}.
The prediction with {rows_now} rows gives {val_nf16_sub}. So the average is not a fix.

### 22. The stage five gate

**Message:** None of the four configurations passed the gate.

**Body:**
[table: gate]
- The floor on the same case: {gate_floor_cp}
Source: The gate record of stage five.

**Presenter notes:**
Stage five rebuilt a published PINN on this study grid. The gate compares the result with SU2 on one
validation case. No configuration passed.

The Cp error was {gate_cp_T1} for the first configuration. SU2 on the coarse grid scores {gate_floor_cp}.
All four runs ended in a uniform flow field.

### 23. Cost bases

**Message:** The PINN cost ratio depends on how a method counts GPU time and CPU time.

**Body:**
[table: costs]
- Wall time against wall time: {pinn_ratio_wall}
- CPU time: {pinn_ratio_cpu}. Per phase: {pinn_ratio_phase}.
Source: The cost records of the head-to-head stage.

**Presenter notes:**
The PINN trains on a GPU and then on a CPU. So the cost depends on the time basis.

On wall time the ratio to SU2 is {pinn_ratio_wall:say} times. On CPU time it is {pinn_ratio_cpu:say} times.
The per-phase rule gives {pinn_ratio_phase:say} times. The table lists the costs of every method.
