# Podcast source

This file is the source of the podcast script. A line that starts with `H:` is the host. A line that
starts with `P:` is the presenter. The placeholders work as in the outline. `{name:say}` gives a value
at speaking precision. The build lists every spoken number with its exact value.

H: What did this study set out to do?
P: I compared four ways to calculate airflow around airfoils. SU2 gives the reference answer.
P: A Fourier neural operator, a linear model and a physics-informed network try to match it. SU2 solved {n_cases_train:say} training cases.

H: Did every SU2 case converge?
P: No. The study requested {n_cases_requested:say} cases, and {n_cases_not_converged:say} did not converge.
P: Those cases stay out of the data. I call them not converged because the solver stopped on its budget.

H: How do you score the methods?
P: Every method gets the same scorer. I give each error as a multiple of the floor.
P: The floor is the error of SU2 itself on the coarse grid. A multiple of {floor_r:say} times means the method is as good as SU2 on that grid.

H: How big is the floor?
P: In range on subcritical cases the floor is {floor_nf_sub:say}. On supercritical cases it is {floor_nf_sup:say}.
P: In extrapolation it is {floor_nf_ext:say}. SU2 itself loses accuracy when shocks appear.

H: How accurate is the neural operator?
P: In range on subcritical cases it scores {fno_r_sub:say} times the floor. The linear model scores {pod_r_sub:say} times.
P: The two models are level on these easy cases.

H: Where does the neural operator win?
P: It wins on supercritical cases, where shocks move with the inputs. It scores {fno_r_sup:say} times the floor there.
P: The linear model scores {pod_r_sup:say} times. A linear basis handles moving shocks badly.

H: How does the neural operator do on its own training grid?
P: Well. On subcritical cases it scores {fno128_r_sub:say} times the floor there.
P: But that comparison uses a coarser grid. So I do not put it beside the floor without a warning.

H: What happens outside the training range?
P: Every method fails there. The neural operator scores {fno_r_ext:say} times the floor.
P: The linear model scores {pod_r_ext:say} times. No method reaches the floor.

H: What about the physics-informed network?
P: It is not competitive. It scores {pinn_r_sub:say} times the floor on subcritical cases.
P: It gives too little lift on {pinn_cases_lift_low} showcase cases.

H: Why did that network fail?
P: The first version used the Euler equations. It converged to a state of fluid at rest.
P: A later rebuild of a published network failed its gate. The pressure error was {gate_cp_T1:say} on the first configuration.

H: What does a new case cost?
P: SU2 needs {su2_case_cpu_s:say} of CPU time for each case. The neural operator answers in {fno_query_s:say}.
P: But the neural operator needs {fno_fixed_hours:say} of training first.

H: When does the neural operator pay off?
P: It breaks even after {be_fno:say} new cases. The linear model breaks even after {be_pod:say}.
P: For fewer cases, run SU2. For many more, the neural operator wins.

H: Is the cost comparison fair to the physics-informed network?
P: The cost depends on the time basis. On wall time it costs {pinn_ratio_wall:say} times as much as SU2.
P: On CPU time it costs {pinn_ratio_cpu:say} times as much. Either way, SU2 wins for one case.

H: How much training data does the neural operator need?
P: With the largest training set it scores {de_fno_x_896:say} times the floor. With the smallest set it scores {de_fno_x_64:say} times.
P: The error still falls at the largest size. More data would help.

H: Did your predictions hold?
P: The second prediction held, at {be_fno:say} cases. The first held on wall time only. The third held in part.
P: Without the Kutta condition the lift is {lift_low_nokutta:say} low. With it, the lift is still {lift_low_pure:say} low.

H: What surprised you?
P: A single padding row. With {rows_before:say} rows the neural operator scored {fno17_r_sub:say} times the floor on subcritical cases.
P: With {rows_now:say} rows it scores {fno_r_sub:say} times. I changed nothing else.

H: What is padding?
P: The network adds zero rows in the radial direction before each Fourier transform. This stops a wrap from the outer boundary onto the wall.
P: The transfer error between the coarse and the fine grid fell from {transfer17:say} to {transfer16:say}.

H: Which padding rules did the design use?
P: The first rule keeps the padded span the same on every grid. The second rule keeps the Fourier period the same.
P: The second rule gave {rows_before:say} rows on the fine grid. The first rule gives {rows_now:say} rows.

H: Why did you change the rule?
P: A single Fourier layer is exact with the second rule for a special field. The trained networks do not have that field.
P: They did better with the first rule. The transfer error was {sweep_transfer_17:say} at the old row count and {sweep_transfer_16:say} at the new one.

H: Did you train the models again?
P: No. Both rules use the same number of rows on the training grid. I only re-evaluated the trained models.
P: The costs stay the same. The break-even stays at {be_fno:say} cases.

H: Why does one row matter so much?
P: The transfer error has a sharp minimum. The lowest point lies at {sweep_min_rows:say} rows.
P: Straight lines through both sides meet at {sweep_vertex:say} rows. So the best row count lies between two whole numbers.

H: Does the training create this minimum?
P: No. A network without training shows the same minimum, at {untrained_vertex:say} rows.
P: So the effect comes from the operator, not from the data.

H: What is the drag offset?
P: I define it as the drag on the fine grid minus the drag on the coarse grid. The median drag error on the test cases was {drag_med_17:say} with the old padding.
P: It is {drag_med_16:say} with the new padding. On the coarse grid it is {drag_med_128:say}.

H: Can you remove the offset?
P: No whole row count removes it. On the validation cases the offset crosses zero at {cross_val:say} rows.
P: Averaging two predictions removes the drag offset. But the near-field error rises from {val_nf16_sub:say} to {avg_nf_sub:say}.

H: Where does the change act on the airfoil?
P: At the leading and trailing edges. They hold {ends_nodes:say} of the wall nodes and {ends_share:say} of the change.
P: The change follows the radial pressure gradient of the network at the wall.

H: Do you know why?
P: Not fully. I test one idea: a small radial shift of the field. The fitted shift for pressure is {shift_b_p:say}.
P: Where the record does not exist yet, I make no claim.

H: Are the results stable across seeds?
P: Across three seeds the near-field error on subcritical cases runs from {seed_nf_min:say} to {seed_nf_max:say}.
P: The wall-weighted loss is worse. It gives {lossb_nf_sub:say} on the same cases.

H: Do the shocks stay sharp?
P: With the old padding the neural operator missed {missed_17:say} true shocks in range.
P: With the new padding it misses {missed_16:say}.

H: What would you test next?
P: I would test the idea of a radial shift. The record of the fit holds an R squared of {shift_r2_p:say}, once it exists.
P: I would also test a way to evaluate on the fine grid that needs no whole row count.

H: What should an engineer take away?
P: Test every change of resolution. One padding row moved the transfer error from {transfer17:say} to {transfer16:say}.
P: For many queries in a sampled range, the neural operator repays its training after {be_fno:say} cases. Every number here comes from a record.
