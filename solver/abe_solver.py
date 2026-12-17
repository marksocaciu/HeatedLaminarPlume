from math import e

from utils.imports import *
from solver.solver import *
from solver.params_bcs import *
from solver.biot import *
from utils.results import *

def build_nonlinear_ABE_problem(
    W, w,
    psi_p, psi_u, psi_T,
    mu, kappa, f_b,
    sub_dx, sub_ds, qn_air,
    fEc: fenics.Constant,
    buoyancy_scale=1.0,
    qn_scale=1.0,
    include_convection=True,
    convection_scale=1.0,
    SUPG=False,
):
    inner, dot, grad, div, sym = fenics.inner, fenics.dot, fenics.grad, fenics.div, fenics.sym

    p, u, T = fenics.split(w)

    buoyancy_scale_c = fenics.Constant(float(buoyancy_scale))
    convection_scale_c = fenics.Constant(float(convection_scale))
    qn_scale_c = fenics.Constant(float(qn_scale))
    gvec = fenics.Constant((0.0, -1.0))

    mass = -psi_p * div(u)

    convection_term = (
        convection_scale_c * dot(grad(u), u)
        if include_convection else fenics.Constant((0.0, 0.0))
    )

    momentum = (
        dot(psi_u, convection_term + buoyancy_scale_c * f_b)
        - div(psi_u) * p
        + 2.0 * mu * inner(sym(grad(psi_u)), sym(grad(u)))
    )
    energy = dot(grad(psi_T), kappa * grad(T) - T * u * convection_scale_c) \
        - psi_T * fEc * dot(gvec, u)                    # extra thermal coupling therm

    h = fenics.CellDiameter(W.mesh())
    u_norm = fenics.sqrt(fenics.dot(u, u) + fenics.Constant(1.0e-14))

    tau_supg = 1.0 / fenics.sqrt(
            (2.0 * convection_scale_c * u_norm / h)**2
            + (4.0 * kappa / h**2)**2
        )

    R_T = (
        convection_scale_c * fenics.div(T * u)
        - fenics.div(kappa * fenics.grad(T))
        - fEc * fenics.dot(gvec, u)
    )

    energy += tau_supg * convection_scale_c * fenics.dot(u, fenics.grad(psi_T)) * R_T
        
    F = (mass + momentum + energy) * sub_dx


    F += -(qn_scale_c * kappa) * qn_air * psi_T * sub_ds(INTERFACE_TAG)

    JF = fenics.derivative(F, w, fenics.TrialFunction(W))
    return F, JF

def build_ptc_abe_problem(
    W, w, w_prev,
    psi_p, psi_u, psi_T,
    mu, kappa, f_b,
    sub_dx, sub_ds, qn_air,
    dtau,
    buoyancy_scale=1.0,
    qn_scale=1.0,
    include_convection=True,
    convection_scale=1.0,
    fEc: fenics.Constant = fenics.Constant(0.0),
    SUPG = False,
):
    """
    Backward-Euler pseudo-transient problem for the mixed steady system.

    The pseudo-time mass is added only to velocity and temperature.
    Pressure remains algebraic, which is appropriate for incompressible flow.
    """
    inner, dot, grad, div, sym = fenics.inner, fenics.dot, fenics.grad, fenics.div, fenics.sym

    p, u, T = fenics.split(w)
    _, u_prev, T_prev = fenics.split(w_prev)

    buoyancy_scale_c = fenics.Constant(float(buoyancy_scale))
    convection_scale_c = fenics.Constant(float(convection_scale))
    qn_scale_c = fenics.Constant(float(qn_scale))
    dtau_c = fenics.Constant(float(dtau))

    convection_term = (
        convection_scale_c * dot(grad(u), u)
        if include_convection else fenics.Constant((0.0, 0.0))
    )

    mass = -psi_p * div(u)

    pseudo_velocity = (1.0 / dtau_c) * inner(psi_u, u - u_prev)
    pseudo_temperature = (1.0 / dtau_c) * psi_T * (T - T_prev)

    momentum = (
        dot(psi_u, convection_term + buoyancy_scale_c * f_b)
        - div(psi_u) * p
        + 2.0 * mu * inner(sym(grad(psi_u)), sym(grad(u)))
    )

    gvec = fenics.Constant((0.0, -1.0))
    energy = dot(grad(psi_T), kappa * grad(T) - T * u * convection_scale_c)  \
        - psi_T * fEc * dot(gvec, u)                    # extra thermal coupling therm
    
    h = fenics.CellDiameter(W.mesh())
    u_norm = fenics.sqrt(fenics.dot(u, u) + fenics.Constant(1.0e-14))

    tau_supg = 1.0 / fenics.sqrt(
            (2.0 / dtau_c)**2
            + (2.0 * convection_scale_c * u_norm / h)**2
            + (4.0 * kappa / h**2)**2
        )

    R_T = (
        (T - T_prev) / dtau_c
        + convection_scale_c * fenics.div(T * u)
        - fenics.div(kappa * fenics.grad(T))
        - fEc * fenics.dot(gvec, u)
    )

    energy += tau_supg * convection_scale_c * fenics.dot(u, fenics.grad(psi_T)) * R_T
    
    F = (mass + pseudo_velocity + momentum + pseudo_temperature + energy) * sub_dx

    F += -(qn_scale_c * kappa) * qn_air * psi_T * sub_ds(INTERFACE_TAG)

    JF = fenics.derivative(F, w, fenics.TrialFunction(W))
    return F, JF

def repair_abe_mixed_state(
    W,
    w_state,
    scales,
    T_ambient=292.95,
    T_floor=250.0,
    T_ceiling=500.0,
    reset_pressure=True,
    velocity_damping=0.25,
):
    """
    Emergency repair for corrupted ABE mixed state.

    w_state contains nondimensional fields:
        p*, u*, theta

    theta = (T - T_ambient) / dTref

    Bad temperature DOFs are reset to ambient, i.e. theta = 0.
    Velocity is damped globally because corrupted temperature has already
    contaminated buoyancy and pressure.
    """

    p, u, theta = w_state.split(deepcopy=True)

    theta_min_allowed = (float(T_floor) - float(T_ambient)) / float(scales.dTref)
    theta_max_allowed = (float(T_ceiling) - float(T_ambient)) / float(scales.dTref)

    theta_arr = theta.vector().get_local()

    bad_theta = (
        ~np.isfinite(theta_arr)
        | (theta_arr < theta_min_allowed)
        | (theta_arr > theta_max_allowed)
    )

    n_bad_theta = int(np.count_nonzero(bad_theta))

    if n_bad_theta > 0:
        theta_arr[bad_theta] = 0.0
        theta.vector().set_local(theta_arr)
        theta.vector().apply("insert")

    # Damp velocity because bad T has likely created bad buoyancy impulses.
    if velocity_damping is not None:
        u.vector()[:] *= float(velocity_damping)
        u.vector().apply("insert")

    # Pressure is only a Lagrange multiplier / hydrodynamic pressure.
    # If it has huge spikes, it is safer to reset it.
    if reset_pressure:
        p.vector().zero()
        p.vector().apply("insert")

    assign_p = fenics.FunctionAssigner(W.sub(0), p.function_space())
    assign_u = fenics.FunctionAssigner(W.sub(1), u.function_space())
    assign_T = fenics.FunctionAssigner(W.sub(2), theta.function_space())

    assign_p.assign(w_state.sub(0), p)
    assign_u.assign(w_state.sub(1), u)
    assign_T.assign(w_state.sub(2), theta)

    print0(
        "ABE emergency repair: "
        f"bad theta DOFs reset={n_bad_theta}, "
        f"theta_allowed=[{theta_min_allowed:.3e}, {theta_max_allowed:.3e}], "
        f"velocity_damping={velocity_damping}, "
        f"reset_pressure={reset_pressure}"
    )

    return n_bad_theta

def rebuild_abe_state_from_conduction(
    experiment,
    W,
    w_state,
    sub_mesh_star,
    sub_ds,
    qn_air,
    kappa,
    scales,
):
    """
    Emergency restart recovery.

    Discards corrupted velocity and pressure.
    Rebuilds theta from the pure conduction problem:

        div(kappa grad(theta)) = 0

    with imposed heat flux on the wire and theta=0 on outer walls.
    """

    V_theta = W.sub(2).collapse()

    theta = fenics.Function(V_theta)
    v = fenics.TestFunction(V_theta)
    dtheta = fenics.TrialFunction(V_theta)

    # Same thermal equation structure as ABE energy equation,
    # but without velocity/convection and without fEc coupling.
    a = fenics.inner(kappa * fenics.grad(dtheta), fenics.grad(v)) * fenics.dx
    L = kappa * qn_air * v * sub_ds(INTERFACE_TAG)

    x_min = experiment.dimensions.domain.x_min / scales.Lref
    x_max = experiment.dimensions.domain.x_max / scales.Lref
    y_min = experiment.dimensions.domain.y_min / scales.Lref
    y_max = experiment.dimensions.domain.y_max / scales.Lref

    class OuterWalls(fenics.SubDomain):
        def inside(self, x, on_boundary):
            return on_boundary and (
                fenics.near(x[0], x_min, 1.0e-10)
                or fenics.near(x[0], x_max, 1.0e-10)
                or fenics.near(x[1], y_min, 1.0e-10)
                or fenics.near(x[1], y_max, 1.0e-10)
            )

    bc_theta = fenics.DirichletBC(V_theta, fenics.Constant(0.0), OuterWalls())

    fenics.solve(
        a == L,
        theta,
        [bc_theta],
        solver_parameters={"linear_solver": "mumps"},
    )

    p, u, _ = w_state.split(deepcopy=True)

    p.vector().zero()
    p.vector().apply("insert")

    u.vector().zero()
    u.vector().apply("insert")

    assign_p = fenics.FunctionAssigner(W.sub(0), p.function_space())
    assign_u = fenics.FunctionAssigner(W.sub(1), u.function_space())
    assign_T = fenics.FunctionAssigner(W.sub(2), theta.function_space())

    assign_p.assign(w_state.sub(0), p)
    assign_u.assign(w_state.sub(1), u)
    assign_T.assign(w_state.sub(2), theta)

    print0(
        "ABE emergency recovery: discarded corrupted p/u and rebuilt theta "
        "from pure conduction field."
    )

def solve_abe_ptc_stage(
    experiment: Experiment,
    run_root,
    W: fenics.FunctionSpace,
    w: fenics.Function,
    w_n: fenics.Function,
    psi_p, psi_u, psi_T,
    mu, kappa, f_b, T_c, T_air_bc,
    sub_dx, sub_ds, sub_ft, qn_air,
    buoyancy_scale=1.0,
    qn_scale=1.0,
    convection_scale=1.0,
    dtau_init=1e-5,
    dtau_min=1e-8,
    dtau_max=1e-4,
    max_steps=100,
    update_tol=1e-8,
    residual_tol=1e-8,
    warmup_steps=10,
    ptc_relaxation=1.0,
    ptc_max_newton_it=20,
    ptc_atol=1e-9,
    ptc_rtol=1e-8,
    steady_polish=False,
    steady_relaxation_schedule=(1.0, 0.7, 0.5),
    polish_maxit=20,
    growth_factor=1.20,
    shrink_factor=0.50,
    drift_window=5,
    residual_improve_factor=0.95,
    residual_worsen_factor=1.02,
    residual_check_every=5,
    log_every=5,
    probe_ys=(2.0, 5.0, 10.0, 15.0),
    x_probe=0.0,
    stage_name="ptc_stage",
    strict_steady=True,
):
    """
    Solve one pseudo-transient continuation stage with fixed
    buoyancy/heat/convection scales.

    strict_steady=True:
        require both update and steady residual tolerances

    strict_steady=False:
        allow a looser "stage_relaxed" exit to be used as an initial
        condition for the next continuation stage
    """
    scales = compute_nondimensional_scales(experiment)
    boundary_conditions = set_bcs(W, sub_ft, T_air_bc, T_c, experiment, scales)

    # Accepted state lives in w_n
    copy_state(w, w_n)

    w_prev = fenics.Function(W)
    accepted_steps = 0
    rejected_steps = 0

    dtau = float(dtau_init)
    pseudo_time = 0.0

    history = []
    rel_hist = []
    res_hist = []
    T_hist = []

    info = {
        "status": "not_converged",
        "stage_name": stage_name,
        "n_steps": 0,
        "accepted_steps": 0,
        "rejected_steps": 0,
        "final_dtau": dtau,
        "final_rel_update": None,
        "final_steady_residual": None,
        "steady_polished": False,
        "history": history,
        "buoyancy_scale": float(buoyancy_scale),
        "qn_scale": float(qn_scale),
        "convection_scale": float(convection_scale),
    }

    prev_steady_res = None
    prev_rel_update = None

    dtau_c = fenics.Constant(dtau)
    buoyancy_scale_c = fenics.Constant(float(buoyancy_scale))
    qn_scale_c = fenics.Constant(float(qn_scale))
    convection_scale_c = fenics.Constant(float(convection_scale))

    copy_state(w_prev, w_n)

    # Build reusable forms once
    F_ptc, JF_ptc = build_ptc_abe_problem(
        W=W, w=w, w_prev=w_prev,
        psi_p=psi_p, psi_u=psi_u, psi_T=psi_T,
        mu=mu, kappa=kappa, f_b=f_b,
        sub_dx=sub_dx, sub_ds=sub_ds, qn_air=qn_air,
        dtau=dtau_c,
        buoyancy_scale=buoyancy_scale_c,
        qn_scale=qn_scale_c,
        include_convection=True,
        convection_scale=convection_scale_c,
        fEc=fenics.Constant(scales.fEc_abe)
    )

    F_steady, JF_steady = build_nonlinear_ABE_problem(
        W=W, w=w,
        psi_p=psi_p, psi_u=psi_u, psi_T=psi_T,
        mu=mu, kappa=kappa, f_b=f_b,
        sub_dx=sub_dx, sub_ds=sub_ds, qn_air=qn_air,
        buoyancy_scale=buoyancy_scale_c,
        qn_scale=qn_scale_c,
        include_convection=True,
        convection_scale=convection_scale_c,
        fEc=fenics.Constant(scales.fEc_abe)
    )

    # safe_stage_name = stage_name.replace(" ", "_").replace("/", "_")
    # log_path = os.path.join(
    #     run_root,
    #     "abs",
    #     f"ptc_history_{safe_stage_name}.csv",
    # )
    # csv_fieldnames = init_ptc_csv(log_path, probe_ys)

    print0("\n" + "-" * 72)
    print0(f"Starting PTC stage: {stage_name}")
    print0(f"  buoyancy_scale   = {float(buoyancy_scale):.3f}")
    print0(f"  qn_scale         = {float(qn_scale):.3f}")
    print0(f"  convection_scale = {float(convection_scale):.3f}")
    print0(f"  strict_steady    = {strict_steady}")
    print0("-" * 72)

    for step in range(1, max_steps + 1):
        copy_state(w_prev, w_n)
        copy_state(w, w_n)

        print0(f"\n=== {stage_name} | step {step:04d} | dtau={dtau:.3e} ===")

        try:
            base_solver(
                F_ptc, w, boundary_conditions, JF_ptc,
                relaxation=ptc_relaxation,
                maxit=ptc_max_newton_it,
                atol=ptc_atol,
                rtol=ptc_rtol,
            )
        except RuntimeError as err:
            rejected_steps += 1
            dtau = max(dtau_min, shrink_factor * dtau)
            dtau_c.assign(dtau)

            print0(f"PTC Newton failed. Shrinking dtau -> {dtau:.3e}")
            print0(f"Failure reason: {err}")

            if dtau <= dtau_min * (1.0 + 1e-12):
                info["status"] = "failed_dtau_min"
                info["n_steps"] = step
                info["accepted_steps"] = accepted_steps
                info["rejected_steps"] = rejected_steps
                info["final_dtau"] = dtau
                return w_n, info

            continue

        rel_update = vector_relative_update(w, w_prev)

        if step == 1 or step % residual_check_every == 0:
            steady_res = assembled_residual_norm(F_steady, boundary_conditions)
        else:
            steady_res = prev_steady_res if prev_steady_res is not None else float("nan")

        if step == 1 or step % log_every == 0:
            diag = collect_ptc_probe_diagnostics(
                w=w,
                sub_dx=sub_dx,
                probe_ys=probe_ys,
                x_probe=x_probe,
            )
        else:
            diag = {
                "u_l2": float("nan"),
                "T_l2": float("nan"),
                "kinetic_energy": float("nan"),
            }
            for y in probe_ys:
                tag = str(y).replace(".", "p")
                diag[f"uy_y{tag}"] = float("nan")
                diag[f"T_y{tag}"] = float("nan")

        history.append({
            "step": step,
            "dtau": dtau,
            "rel_update": rel_update,
            "steady_residual": steady_res,
            **diag,
        })
        rel_hist.append(rel_update)
        res_hist.append(steady_res if np.isfinite(steady_res) else np.nan)
        T_hist.append(diag["T_l2"] if np.isfinite(diag["T_l2"]) else np.nan)

        print0(
            f"Accepted {stage_name} step {step:04d}: "
            f"rel_update={rel_update:.3e}, "
            f"steady_residual={steady_res:.3e}, "
            f"||u||={diag['u_l2']:.3e}, "
            f"||T||={diag['T_l2']:.3e}"
        )

        # accept step
        copy_state(w_n, w)
        accepted_steps += 1
        pseudo_time += dtau

        if step == 1 or step % log_every == 0:
            row = {
                "step": step,
                "pseudo_time": pseudo_time,
                "dtau": dtau,
                "rel_update": rel_update,
                "steady_residual": steady_res,
                **diag,
            }
            # append_ptc_csv(log_path, csv_fieldnames, row)

        # stage acceptance
        # For intermediate continuation stages, do not accept merely because the
        # pseudo-time update is small. Also require either a meaningful drop in
        # the steady residual relative to the start of the stage, or an absolute
        # residual small enough to be a credible seed for the next stage.
        finite_res = [v for v in res_hist if np.isfinite(v)]
        initial_stage_res = finite_res[0] if finite_res else np.nan
        stage_residual_ratio = (
            steady_res / initial_stage_res
            if np.isfinite(steady_res) and np.isfinite(initial_stage_res) and initial_stage_res > 0.0
            else np.nan
        )

        if strict_steady:
            stage_converged = (
                rel_update < update_tol and
                np.isfinite(steady_res) and
                steady_res < residual_tol
            )
        else:
            intermediate_update_tol = max(update_tol, 1e-4)
            # Early relaxed stages can be acceptable seeds even when the strict
            # steady residual is not tiny, but the allowed absolute residual must
            # stay modest and scale with the amount of convection turned on.
            intermediate_abs_residual_tol = 0.5 + 5.0 * float(convection_scale)
            # If the residual is not already below the absolute cap, still demand
            # at least a small but meaningful reduction over the stage.
            intermediate_required_drop = 0.95  # require at least 5% drop

            stage_converged = (
                rel_update < intermediate_update_tol and
                np.isfinite(steady_res) and
                (
                    steady_res < intermediate_abs_residual_tol or
                    (
                        np.isfinite(stage_residual_ratio) and
                        stage_residual_ratio < intermediate_required_drop
                    )
                )
            )

        if stage_converged:
            print0(f"{stage_name}: stage convergence criterion satisfied.")

            if strict_steady and steady_polish:
                ok, used_relax, last_error = try_newton_stage_FJF_outside(
                    F=F_steady,
                    JF=JF_steady,
                    w=w,
                    w_n=w_n,
                    boundary_conditions=boundary_conditions,
                    relaxation_schedule=steady_relaxation_schedule,
                    maxit=polish_maxit,
                    atol=1e-10,
                    rtol=1e-9,
                    stage_name=f"{stage_name}_final_steady_polish",
                )

                if ok:
                    copy_state(w_n, w)
                    info["steady_polished"] = True
                    print0(f"Final steady polish succeeded with relaxation={used_relax:.3f}")
                else:
                    print0(f"Final steady polish failed: {last_error}")

            info["status"] = "steady" if strict_steady else "stage_relaxed"
            info["n_steps"] = step
            info["accepted_steps"] = accepted_steps
            info["rejected_steps"] = rejected_steps
            info["final_dtau"] = dtau
            info["final_rel_update"] = rel_update
            info["final_steady_residual"] = steady_res
            copy_state(w, w_n)
            return w, info

        # Relaxed-stage plateau acceptor:
        # if updates are already tiny, the residual is modest for the current
        # continuation level, and the residual has flattened out across the most
        # recent accepted steps, accept this stage as a usable seed instead of
        # forcing it to march until max_steps.
        if not strict_steady and step >= max(warmup_steps, 6):
            finite_recent = [v for v in res_hist[-5:] if np.isfinite(v)]
            if len(finite_recent) >= 4 and np.isfinite(steady_res):
                rmin_recent = min(finite_recent)
                rmax_recent = max(finite_recent)
                plateau_ref = max(abs(initial_stage_res), 1.0) if np.isfinite(initial_stage_res) else 1.0
                residual_plateaued = (rmax_recent - rmin_recent) <= 0.02 * plateau_ref

                # For intermediate continuation stages, the absolute steady residual
                # can legitimately sit well above O(1) while still providing a very
                # good seed for the next stage. Use a cap tied to the stage-entry
                # residual instead of a hard small absolute threshold.
                relaxed_abs_cap = max(
                    0.5 + 5.0 * float(convection_scale),
                    1.05 * plateau_ref + 1e-12,
                )

                if (
                    rel_update < max(update_tol, 1e-4) and
                    steady_res <= relaxed_abs_cap and
                    residual_plateaued
                ):
                    print0(f"{stage_name}: relaxed-stage residual plateau detected; accepting stage as usable seed.")
                    info["status"] = "stage_relaxed"
                    info["n_steps"] = step
                    info["accepted_steps"] = accepted_steps
                    info["rejected_steps"] = rejected_steps
                    info["final_dtau"] = dtau
                    info["final_rel_update"] = rel_update
                    info["final_steady_residual"] = steady_res
                    copy_state(w, w_n)
                    return w, info

        # drift / plateau detector
        if step >= max(warmup_steps, drift_window + 2):
            finite_res = [v for v in res_hist if np.isfinite(v)]
            finite_T = [v for v in T_hist if np.isfinite(v)]

            if len(finite_res) >= 1 and len(finite_T) >= drift_window:
                initial_res = finite_res[0]
                no_real_residual_drop = steady_res > 0.98 * initial_res
                rel_is_rising = history_window_increasing(rel_hist, window=drift_window)
                T_is_rising = history_window_nondecreasing(finite_T, window=drift_window)

                if no_real_residual_drop and rel_is_rising and T_is_rising:
                    print0(f"{stage_name}: drifting instead of relaxing to steady state.")
                    info["status"] = "drifting_or_not_steady"
                    info["n_steps"] = step
                    info["accepted_steps"] = accepted_steps
                    info["rejected_steps"] = rejected_steps
                    info["final_dtau"] = dtau
                    info["final_rel_update"] = rel_update
                    info["final_steady_residual"] = steady_res
                    copy_state(w, w_n)
                    return w, info

            # Stronger plateau detector for the final strict-steady stage:
            # if the steady residual stays nearly flat for a sustained window,
            # abort instead of marching indefinitely with tiny pseudo-time updates.
            if strict_steady and len(finite_res) >= 10:
                initial_res = finite_res[0]
                recent_res = finite_res[-10:]
                rmin = min(recent_res)
                rmax = max(recent_res)
                if initial_res > 0.0:
                    plateau_band = (rmax - rmin) / initial_res
                    if rmin > 0.95 * initial_res and plateau_band < 0.02:
                        print0(f"{stage_name}: steady residual plateau detected; aborting final stage.")
                        info["status"] = "steady_residual_plateau"
                        info["n_steps"] = step
                        info["accepted_steps"] = accepted_steps
                        info["rejected_steps"] = rejected_steps
                        info["final_dtau"] = dtau
                        info["final_rel_update"] = rel_update
                        info["final_steady_residual"] = steady_res
                        copy_state(w, w_n)
                        return w, info

        # dtau controller
        if step < warmup_steps:
            pass
        else:
            if prev_steady_res is not None and prev_rel_update is not None and np.isfinite(steady_res):
                improved = (
                    steady_res < residual_improve_factor * prev_steady_res and
                    rel_update <= prev_rel_update
                )
                worsened = steady_res > residual_worsen_factor * prev_steady_res
                plateauing = (
                    abs(steady_res - prev_steady_res) <= 0.01 * max(abs(prev_steady_res), 1.0)
                    and rel_update < prev_rel_update
                )

                if worsened:
                    dtau = max(dtau_min, shrink_factor * dtau)
                    dtau_c.assign(dtau)
                    print0(f"Steady residual worsened -> shrink dtau to {dtau:.3e}")
                elif improved:
                    dtau = min(dtau_max, growth_factor * dtau)
                    dtau_c.assign(dtau)
                    print0(f"Steady residual improved -> grow dtau to {dtau:.3e}")
                elif strict_steady and plateauing:
                    dtau = min(dtau_max, growth_factor * dtau)
                    dtau_c.assign(dtau)
                    print0(f"Steady residual plateau with shrinking updates -> grow dtau to {dtau:.3e}")
                else:
                    print0("Keeping dtau unchanged.")
            else:
                print0("Keeping dtau unchanged.")

        if np.isfinite(steady_res):
            prev_steady_res = steady_res
        prev_rel_update = rel_update

    copy_state(w, w_n)

    info["status"] = "max_steps_reached"
    info["n_steps"] = max_steps
    info["accepted_steps"] = accepted_steps
    info["rejected_steps"] = rejected_steps
    info["final_dtau"] = dtau
    info["final_rel_update"] = rel_hist[-1] if rel_hist else None
    finite_res = [v for v in res_hist if np.isfinite(v)]
    info["final_steady_residual"] = finite_res[-1] if finite_res else None

    return w, info

def solve_ptc_abe_continuation(
    experiment: Experiment,
    run_root,
    W: fenics.FunctionSpace,
    w: fenics.Function,
    w_n: fenics.Function,
    psi_p, psi_u, psi_T,
    mu, kappa, f_b, T_c, T_air_bc,
    sub_dx, sub_ds, sub_ft, qn_air,
    stages=None,
    save_obj = None,
    dtau_init=1e-5,
    dtau_min=1e-8,
    dtau_max=1e-4,
    stage_max_steps=40,
    final_stage_max_steps=150,
    update_tol=1e-8,
    residual_tol=1e-8,
):
    """
    Continuation in (lambda, convection_scale), using PTC as the inner stage solver.
    """
    if stages is None:
        stages = [
            # {"name": "L0.10_C0.00", "lambda": 0.10, "conv": 0.00, "strict": False},
            # {"name": "L0.30_C0.00", "lambda": 0.30, "conv": 0.00, "strict": False},
            {"name": "L0.50_C0.10", "lambda": 0.50, "conv": 0.10, "strict": False},
            {"name": "L0.70_C0.20", "lambda": 0.70, "conv": 0.20, "strict": False},
            {"name": "L0.85_C0.25", "lambda": 0.85, "conv": 0.25, "strict": False},
            {"name": "L1.00_C0.30", "lambda": 1.00, "conv": 0.30, "strict": False},
            {"name": "L1.00_C0.50", "lambda": 1.00, "conv": 0.50, "strict": False},
            {"name": "L1.00_C0.70", "lambda": 1.00, "conv": 0.70, "strict": False},
            {"name": "L1.00_C0.85", "lambda": 1.00, "conv": 0.85, "strict": False},
            {"name": "L1.00_C0.90", "lambda": 1.00, "conv": 0.90, "strict": False},
            {"name": "L1.00_C0.95", "lambda": 1.00, "conv": 0.95, "strict": False},
            {"name": "L1.00_C1.00", "lambda": 1.00, "conv": 1.00, "strict": True},
        ]

    continuation_history = []

    for k, stage in enumerate(stages, start=1):
        stage_name = stage["name"]
        lam = float(stage["lambda"])
        conv = float(stage["conv"])
        strict = bool(stage.get("strict", False))

        print0("\n" + "=" * 72)
        print0(f"PTC continuation stage {k}/{len(stages)}: {stage_name}")
        print0(f"  lambda            = {lam:.3f}")
        print0(f"  convection_scale  = {conv:.3f}")
        print0(f"  strict_steady     = {strict}")
        print0("=" * 72)

        stage_steps = final_stage_max_steps if strict else stage_max_steps

        w, stage_info = solve_abe_ptc_stage(
            experiment=experiment,
            run_root=run_root,
            W=W,
            w=w,
            w_n=w_n,
            psi_p=psi_p, psi_u=psi_u, psi_T=psi_T,
            mu=mu, kappa=kappa, f_b=f_b, T_c=T_c, T_air_bc=T_air_bc,
            sub_dx=sub_dx, sub_ds=sub_ds, sub_ft=sub_ft, qn_air=qn_air,
            buoyancy_scale=lam,
            qn_scale=lam,
            convection_scale=conv,
            dtau_init=dtau_init,
            dtau_min=dtau_min,
            dtau_max=dtau_max,
            max_steps=stage_steps,
            update_tol=update_tol,
            residual_tol=residual_tol,
            warmup_steps=10,
            residual_check_every=5,
            log_every=5,
            stage_name=stage_name,
            strict_steady=strict,
            steady_polish=strict,
            ptc_atol=1e-7,
            ptc_rtol=1e-7,
            ptc_max_newton_it=20,
        )

        continuation_history.append({
            "stage": stage_name,
            "lambda": lam,
            "conv": conv,
            "status": stage_info["status"],
            "final_rel_update": stage_info.get("final_rel_update"),
            "final_steady_residual": stage_info.get("final_steady_residual"),
            "accepted_steps": stage_info.get("accepted_steps"),
        })

        print0(
            f"Stage {stage_name} finished with status={stage_info['status']}, "
            f"rel_update={stage_info.get('final_rel_update')}, "
            f"steady_residual={stage_info.get('final_steady_residual')}"
        )

        if strict:
            ok = (stage_info["status"] == "steady")
        else:
            ok = stage_info["status"] in ("steady", "stage_relaxed")

        if not ok:
            return w, {
                "status": "continuation_failed",
                "failed_stage": stage_name,
                "history": continuation_history,
                "last_stage_info": stage_info,
            }

        copy_state(w_n, w)

        # save state
        if save_obj is not None:
            p_star, u_star, theta = w_n.split(deepcopy=True)

            u_dim, p_dim, T_dim = dimensionalize_fields(
                save_obj[1], u_star, p_star, theta,
                save_obj[2].Uref_abe, save_obj[2].dTref, T_ambient,
                experiment.fluid.properties["rho"]
            )

            p_out = save_obj[3].split(".xdmf")[0] + f"_lambda_{int(lam*100):03d}" + f"_conv_{int(conv*100):03d}.xdmf"
            u_out = save_obj[4].split(".xdmf")[0] + f"_lambda_{int(lam*100):03d}" + f"_conv_{int(conv*100):03d}.xdmf"
            t_out = save_obj[5].split(".xdmf")[0] + f"_lambda_{int(lam*100):03d}" + f"_conv_{int(conv*100):03d}.xdmf"

            save_experiment(p_out, save_obj[1], [p_dim])
            save_experiment(u_out, save_obj[1], [u_dim])
            save_experiment(t_out, save_obj[1], [T_dim])

    return w, {
        "status": "continuation_complete",
        "history": continuation_history,
    }

def run_post_abe_continuation_transient(
    experiment: Experiment,
    W: fenics.FunctionSpace,
    w: fenics.Function,
    w_n: fenics.Function,
    psi_p, psi_u, psi_T,
    mu, kappa, f_b, T_c, T_air_bc,
    sub_dx, sub_ds, sub_ft, qn_air,
    sub_mesh_star=None,
    sub_mesh_dim=None,
    sub_ft_dim=None,
    sub_ds_dim=None,
    scales=None,
    p_path: str = "",
    u_path: str = "",
    T_path: str = "",
    probe_heights_m=(0.01, 0.04, 0.08),
    dt_start: float = 1.0e-2,
    dt_growth: float = 1.2,
    dt_cut: float = 0.5,
    dt_hard_cut: float = 0.8,
    dt_min: float = 1.0e-5,
    dt_max: float = 1.0,
    t_end: float = 100.0,
    step_max: int = 20000,
    n_steps: int = 10000,
    save_every: int = 50,
    relaxation: float = 1.0,
    max_newton_it: int = 200,
    max_retries_per_step: int = 8,
    atol: float = 1.0e-9,
    rtol: float = 1.0e-8,
    rel_update_easy: float = 1.0e-3,
    rel_update_hard: float = 5.0e-3,
    rel_update_reject: float = 2.0e-2,
    newton_easy_iters: int = 3,
    newton_hard_iters: int = 8,
    steady_window: int = 25,
    steady_rel_tol: float = 5.0e-3,
    steady_update_tol: float = 1.0e-4,
    diagnostic_every: int = 1,
    history_csv_path: str = "",
    start_time: float = 0.0,
    start_step: int = 0,
    restart_recovered=False,
    restart_step:int = 0,
    stop_at_step: int | None = None,
):
    """
    Long-time backward-Euler transient workflow with rollback, adaptive timestep
    control, diagnostics, and stopping criteria.

    The method starts from the accepted continuation state in ``w_n`` and advances the
    fully coupled target problem (lambda=1, convection_scale=1) in physical time.
    Steps are accepted only after a successful Newton solve and basic sanity checks.
    On failure the state is rolled back, ``dt`` is reduced, and the same physical time
    is retried.
    """
    if scales is None:
        scales = compute_nondimensional_scales(experiment)

    if n_steps is not None:
        step_max = int(n_steps)

    if stop_at_step is not None:
        stop_at_step = int(stop_at_step)
        if stop_at_step < int(start_step):
            print0(
                f"Warning: --stop-at-step={stop_at_step} is smaller than the restart/current step "
                f"{int(start_step)}. The transient loop will not advance."
            )

    restart_recovery_steps = 300

    boundary_conditions = set_bcs(W, sub_ft, T_air_bc, T_c, experiment, scales)

    copy_state(w, w_n)
    w_prev = fenics.Function(W)
    w_last_accepted = fenics.Function(W)
    copy_state(w_last_accepted, w_n)

    # if restart_recovered:
    #     rebuild_abe_state_from_conduction(
    #         experiment=experiment,
    #         W=W,
    #         w_state=w_n,
    #         sub_mesh_star=sub_mesh_star,
    #         sub_ds=sub_ds,
    #         qn_air=qn_air,
    #         kappa=kappa,
    #         scales=scales,
    #     )

    #     copy_state(w, w_n)
    #     copy_state(w_prev, w_n)
    #     copy_state(w_last_accepted, w_n)

    #     dt = min(float(dt_start), 1.0e-7)
    #     relaxation = min(float(relaxation), 0.2)

    #     print0(
    #         "Restart recovery mode: using rebuilt conduction state, "
    #         f"dt={dt:.3e}, relaxation={relaxation:.2f}"
    #     )
    
    dt = float(dt_start)
    t = float(start_time)
    step = int(start_step)
    accepted_steps = 0
    rejected_steps = 0
    history = []
    status = "transient_complete"

    def _load_existing_history_csv(path):
        """Load existing transient history so restart runs continue the same CSV."""
        if not path or not os.path.exists(path) or os.path.getsize(path) == 0:
            return []
        import csv
        rows = []
        try:
            with open(path, "r", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    converted = {}
                    for key, value in row.items():
                        if key is None:
                            continue
                        # if value is None or value == "":
                        #     converted[key] = value
                        #     continue
                        if value is None or str(value).strip() == "":
                            converted[key] = float("nan")
                            continue
                        try:
                            converted[key] = int(value) if key == "step" else float(value)
                        except Exception:
                            converted[key] = value
                    rows.append(converted)
        except Exception as err:
            print0(f"Warning: could not read existing transient history {path}: {err}")
            rows = []
        return rows

    if history_csv_path:
        history = _load_existing_history_csv(history_csv_path)
        if history:
            print0(
                f"Continuing transient history from {history_csv_path} "
                f"with {len(history)} existing rows."
            )
    restart_settle_steps = 10
    restart_rel_update_reject = 5.0e-2
    restart_rel_u_reject = 5e-1
    restart_rel_theta_reject = 1.0e0
    restart_u_abs_max = 1.0e4
    restart_theta_max = 20.0
    restart_theta_min = -15.0

    x_probe = max(1.0e-8, 2.0 * float(sub_mesh_star.hmin())) if sub_mesh_star is not None else 1.0e-8
    if sub_mesh_star is not None:
        for comp in w_n.split(deepcopy=False):
            try:
                comp.set_allow_extrapolation(True)
            except Exception:
                pass

    def _sample_probes(sol_w):
        probes = {}
        try:
            _, u_star, theta_star = sol_w.split(deepcopy=True)
            u_star.set_allow_extrapolation(True)
            theta_star.set_allow_extrapolation(True)

            for y_m in probe_heights_m:
                if sub_mesh_star is None or scales is None:
                    probes[f"uy_{y_m:.3f}m"] = float("nan")
                    probes[f"theta_{y_m:.3f}m"] = float("nan")
                    continue

                y_star = float(y_m) / float(scales.Lref)
                try:
                    u_val = u_star(x_probe, y_star)
                    theta_val = theta_star(x_probe, y_star)
                    probes[f"uy_{y_m:.3f}m"] = float(u_val[1])
                    probes[f"theta_{y_m:.3f}m"] = float(theta_val)
                except Exception:
                    probes[f"uy_{y_m:.3f}m"] = float("nan")
                    probes[f"theta_{y_m:.3f}m"] = float("nan")
        except Exception:
            for y_m in probe_heights_m:
                probes[f"uy_{y_m:.3f}m"] = float("nan")
                probes[f"theta_{y_m:.3f}m"] = float("nan")
        return probes

    def _safe_float_norm(vec):
        try:
            val = float(vec.norm("l2"))
        except Exception:
            return float("nan")
        return val if np.isfinite(val) else float("nan")

    def _relative_function_update(new_f, old_f):
        delta_f = new_f.vector().copy()
        delta_f.axpy(-1.0, old_f.vector())
        return delta_f.norm("l2") / (new_f.vector().norm("l2") + 1.0e-14)

    def _candidate_component_diagnostics(w_candidate, w_old):
        diag = {
            "rel_p": float("nan"),
            "rel_u": float("nan"),
            "rel_theta": float("nan"),
            "p_min": float("nan"),
            "p_max": float("nan"),
            "u_max": float("nan"),
            "theta_min": float("nan"),
            "theta_max": float("nan"),
        }

        try:
            p_new, u_new, theta_new = w_candidate.split(deepcopy=True)
            p_old, u_old, theta_old = w_old.split(deepcopy=True)

            diag["rel_p"] = _relative_function_update(p_new, p_old)
            diag["rel_u"] = _relative_function_update(u_new, u_old)
            diag["rel_theta"] = _relative_function_update(theta_new, theta_old)

            diag["p_min"] = global_vec_min(p_new)
            diag["p_max"] = global_vec_max(p_new)
            diag["theta_min"] = global_vec_min(theta_new)
            diag["theta_max"] = global_vec_max(theta_new)

            if sub_mesh_star is not None:
                Vmag = fenics.FunctionSpace(sub_mesh_star, "CG", 1)
                u_mag = fenics.project(
                    fenics.sqrt(fenics.inner(u_new, u_new)),
                    Vmag,
                    solver_type="mumps",
                )
                diag["u_max"] = global_vec_max(u_mag)

        except Exception as err:
            print0(f"Candidate diagnostic failed: {err}")

        return diag

    def _compute_integral_diagnostics(sol_w):
        diag = {
            "Q_interface_W_per_m": float("nan"),
            "Q_far_W_per_m": float("nan"),
            "heat_imbalance_rel": float("nan"),
            "theta_max": float("nan"),
            "u_max": float("nan"),
        }
        if sub_mesh_star is None:
            return diag

        try:
            _, u_star, theta = sol_w.split(deepcopy=True)
            k_inf = float(experiment.fluid.properties["k"])
            qn_dim = qn_air * fenics.Constant(float(scales.qsurf))
            n = fenics.FacetNormal(sub_mesh_star)
            Q_interface = float(fenics.assemble(qn_dim * sub_ds(INTERFACE_TAG)) * float(scales.Lref))
            Q_far = float(-k_inf * float(scales.dTref) * fenics.assemble(fenics.dot(fenics.grad(theta), n) * sub_ds(OUTER_AIR_TAG)))
            diag["Q_interface_W_per_m"] = Q_interface
            diag["Q_far_W_per_m"] = Q_far
            if abs(Q_interface) > 1.0e-14:
                diag["heat_imbalance_rel"] = abs(Q_interface - Q_far) / abs(Q_interface)
            diag["theta_max"] = global_vec_max(theta)
            try:
                Vmag = fenics.FunctionSpace(sub_mesh_star, "CG", 1)
                umag = fenics.project(fenics.sqrt(fenics.inner(u_star, u_star)), Vmag, solver_type="mumps")
                diag["u_max"] = global_vec_max(umag)
            except Exception:
                diag["u_max"] = float("nan")
        except Exception:
            pass
        return diag

    def _write_history_csv(path, rows):
        """Rewrite the complete history table, preserving all discovered columns."""
        if not path or not rows:
            return
        import csv
        fieldnames = []
        for row in rows:
            for key in row.keys():
                if key not in fieldnames:
                    fieldnames.append(key)
        if is_rank0():
            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

        COMM.Barrier()

    def _append_history_csv(path, row):
        """
        Append a single accepted transient step to transient_history.csv.

        If the existing file has an older/incomplete header, rewrite once with the
        union of old and new columns.  Otherwise append normally.
        """
        if not path or not row:
            return
        import csv
        if is_rank0():
            existing_rows = []
            existing_fields = []
            file_exists = os.path.exists(path) and os.path.getsize(path) > 0

            if file_exists:
                try:
                    with open(path, "r", newline="") as f:
                        reader = csv.DictReader(f)
                        existing_fields = list(reader.fieldnames or [])
                        existing_rows = list(reader)
                except Exception as err:
                    print0(f"Warning: could not inspect existing history CSV {path}: {err}")
                    file_exists = False
                    existing_rows = []
                    existing_fields = []

            fieldnames = list(existing_fields)
            for key in row.keys():
                if key not in fieldnames:
                    fieldnames.append(key)

            if (not file_exists) or (set(row.keys()) - set(existing_fields)):
                with open(path, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    for old_row in existing_rows:
                        writer.writerow(old_row)
                    writer.writerow(row)
            else:
                with open(path, "a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writerow(row)

        COMM.Barrier()

    def _xdmf_time_seconds(t_value):
        """Convert solver time to dimensional seconds for time-labelled XDMF."""
        try:
            velocity_scale = float(scales.Uref_abe if getattr(scales, "Uref_abe", None) is not None else scales.Uref)
            if np.isfinite(velocity_scale) and velocity_scale > 0.0:
                return float(t_value) * float(scales.Lref) / velocity_scale
        except Exception:
            pass
        return float(t_value)

    def _xdmf_dt_seconds(dt_value):
        try:
            velocity_scale = float(scales.Uref_abe if getattr(scales, "Uref_abe", None) is not None else scales.Uref)
            if np.isfinite(velocity_scale) and velocity_scale > 0.0:
                return float(dt_value) * float(scales.Lref) / velocity_scale
        except Exception:
            pass
        return float(dt_value)

    # def _window_mean(values):
    #     vals = [float(v) for v in values if np.isfinite(v)]
    #     if not vals:
    #         return float("nan")
    #     return float(np.mean(vals))
    def _as_finite_float(v):
        try:
            if v is None:
                return None
            if isinstance(v, str):
                v = v.strip()
                if v == "":
                    return None
            x = float(v)
            if np.isfinite(x):
                return x
        except Exception:
            return None
        return None


    def _window_mean(values):
        vals = []
        for v in values:
            x = _as_finite_float(v)
            if x is not None:
                vals.append(x)

        if not vals:
            return float("nan")

        return float(np.mean(vals))

    def _statistically_steady(rows):
        if len(rows) < 2 * steady_window:
            return False, float("nan")
        prev = rows[-2 * steady_window:-steady_window]
        curr = rows[-steady_window:]
        keys = [f"uy_{y:.3f}m" for y in probe_heights_m] + [f"theta_{y:.3f}m" for y in probe_heights_m]
        drifts = []
        for key in keys:
            # m_prev = _window_mean([r.get(key, float("nan")) for r in prev])
            # m_curr = _window_mean([r.get(key, float("nan")) for r in curr])
            # if np.isfinite(m_prev) and np.isfinite(m_curr):
            #     drifts.append(abs(m_curr - m_prev) / (abs(m_curr) + 1.0e-14))
            m_prev = _window_mean([r.get(key, float("nan")) for r in prev])
            m_curr = _window_mean([r.get(key, float("nan")) for r in curr])

            if np.isfinite(float(m_prev)) and np.isfinite(float(m_curr)):
                drifts.append(abs(m_curr - m_prev) / (abs(m_curr) + 1.0e-14))
        if not drifts:
            return False, float("nan")
        mean_update = _window_mean([r.get("rel_update", float("nan")) for r in curr])
        max_drift = max(drifts)
        return (max_drift < steady_rel_tol and np.isfinite(mean_update) and mean_update < steady_update_tol), max_drift

    print0("\n" + "=" * 72)
    print0("Starting post-continuation transient branch")
    print0(f"  dt_start   = {dt_start:.3e}")
    print0(f"  dt_min     = {dt_min:.3e}")
    print0(f"  dt_max     = {dt_max:.3e}")
    print0(f"  dt_growth  = {dt_growth:.3e}")
    print0(f"  dt_cut     = {dt_cut:.3e}")
    print0(f"  t_end      = {t_end:.3e}")
    print0(f"  step_max   = {step_max}")
    print0(f"  stop_at_step = {stop_at_step}")
    print0(f"  save_every = {save_every}")
    print0("  target     = full coupled transient (lambda=1, convection=1)")
    print0("=" * 72)

    while (
        step < int(step_max)
        and t < float(t_end)
        and (stop_at_step is None or step < int(stop_at_step))
    ):
        trial_success = False
        local_retry = 0
        last_error = None

        while not trial_success:
            copy_state(w_prev, w_n)
            copy_state(w, w_n)

            print0(f"\n=== transient step {step + 1:04d} | t={t:.6e} | dt={dt:.3e} | retry={local_retry} ===")

            # if restart_recovered and accepted_steps < restart_recovery_steps:
            #     s = float(accepted_steps + 1) / float(restart_recovery_steps)

            #     qn_scale_step = max(0.05, s)
            #     buoyancy_scale_step = s
            #     convection_scale_step = s
            #     fEc_step = s * scales.fEc_abe

            #     dt = min(dt, 1.0e-7)
            #     relaxation_step = min(relaxation, 0.2)
            # else:
            qn_scale_step = 1.0
            buoyancy_scale_step = 1.0
            convection_scale_step = 1.0
            fEc_step = scales.fEc_abe
            relaxation_step = relaxation

            F_tr, JF_tr = build_ptc_abe_problem(
                    W=W,
                    w=w,
                    w_prev=w_prev,
                    psi_p=psi_p, psi_u=psi_u, psi_T=psi_T,
                    mu=mu, kappa=kappa, f_b=f_b,
                    sub_dx=sub_dx, sub_ds=sub_ds, qn_air=qn_air,
                    dtau=dt,
                    buoyancy_scale=buoyancy_scale_step,
                    qn_scale=qn_scale_step,
                    include_convection=True,
                    convection_scale=convection_scale_step,
                    fEc=fenics.Constant(fEc_step)
                )

            try:
                _, n_newton, _ = base_solver(
                    F_tr, w, boundary_conditions, JF_tr,
                    relaxation=relaxation_step,
                    maxit=max_newton_it,
                    atol=atol,
                    rtol=rtol,
                    return_meta=True,
                )

                delta = w.vector().copy()
                delta.axpy(-1.0, w_n.vector())
                rel_update = delta.norm("l2") / (w.vector().norm("l2") + 1.0e-14)
                mixed_norm = _safe_float_norm(w.vector())
                finite_ok = np.isfinite(mixed_norm)

                in_restart_settle = (
                    bool(restart_recovered)
                    and restart_step is not None
                    and step < int(restart_step) + int(restart_settle_steps)
                )

                rel_update_limit = restart_rel_update_reject if in_restart_settle else rel_update_reject

                candidate_diag = _candidate_component_diagnostics(w, w_n)
                theta_min_allowed = (250.0 - T_ambient) / scales.dTref
                theta_max_allowed = (500.0 - T_ambient) / scales.dTref

                # if candidate_diag["theta_min"] < theta_min_allowed:
                #     raise RuntimeError(
                #         f"Rejecting step: theta_min={candidate_diag['theta_min']:.3e} "
                #         f"< allowed {theta_min_allowed:.3e}"
                #     )

                # if candidate_diag["theta_max"] > theta_max_allowed:
                #     raise RuntimeError(
                #         f"Rejecting step: theta_max={candidate_diag['theta_max']:.3e} "
                #         f"> allowed {theta_max_allowed:.3e}"
                #     )

                print0(
                    "candidate diagnostics: "
                    f"rel_mix={rel_update:.3e}, "
                    f"rel_p={candidate_diag['rel_p']:.3e}, "
                    f"rel_u={candidate_diag['rel_u']:.3e}, "
                    f"rel_theta={candidate_diag['rel_theta']:.3e}, "
                    f"p=[{candidate_diag['p_min']:.3e}, {candidate_diag['p_max']:.3e}], "
                    f"|u|max={candidate_diag['u_max']:.3e}, "
                    f"theta=[{candidate_diag['theta_min']:.3e}, {candidate_diag['theta_max']:.3e}], "
                    f"limit={rel_update_limit:.3e}, "
                    f"restart_settle={in_restart_settle}"
                )

                if not finite_ok or not np.isfinite(rel_update):
                    raise RuntimeError(
                        f"transient step rejected by sanity check: non-finite state, "
                        f"rel_update={rel_update:.3e}, ||w||={mixed_norm}"
                    )


                if in_restart_settle:
                    if (
                        np.isfinite(candidate_diag["rel_u"])
                        and candidate_diag["rel_u"] > restart_rel_u_reject
                    ):
                        raise RuntimeError(
                            f"restart-settle sanity rejection: "
                            f"rel_u={candidate_diag['rel_u']:.3e}, "
                            f"limit={restart_rel_u_reject:.3e}"
                        )

                    if (
                        np.isfinite(candidate_diag["rel_theta"])
                        and candidate_diag["rel_theta"] > restart_rel_theta_reject
                    ):
                        raise RuntimeError(
                            f"restart-settle sanity rejection: "
                            f"rel_theta={candidate_diag['rel_theta']:.3e}, "
                            f"limit={restart_rel_theta_reject:.3e}"
                        )

                    if (
                        np.isfinite(candidate_diag["u_max"])
                        and candidate_diag["u_max"] > restart_u_abs_max
                    ):
                        raise RuntimeError(
                            f"restart-settle sanity rejection: "
                            f"|u|max={candidate_diag['u_max']:.3e}, "
                            f"limit={restart_u_abs_max:.3e}"
                        )

                    if (
                        np.isfinite(candidate_diag["theta_min"])
                        and candidate_diag["theta_min"] < restart_theta_min
                    ):
                        raise RuntimeError(
                            f"restart-settle sanity rejection: "
                            f"theta_min={candidate_diag['theta_min']:.3e}, "
                            f"limit={restart_theta_min:.3e}"
                        )

                    if (
                        np.isfinite(candidate_diag["theta_max"])
                        and candidate_diag["theta_max"] > restart_theta_max
                    ):
                        raise RuntimeError(
                            f"restart-settle sanity rejection: "
                            f"theta_max={candidate_diag['theta_max']:.3e}, "
                            f"limit={restart_theta_max:.3e}"
                        )
                if not in_restart_settle:
                    if rel_update > rel_update_limit:
                        raise RuntimeError(
                            f"transient step rejected by sanity check: "
                            f"rel_update={rel_update:.3e}, "
                            f"limit={rel_update_limit:.3e}, "
                            f"||w||={mixed_norm}"
                        )
                else:
                    # During AMR/restart settling, pressure may re-equilibrate
                    # strongly after interpolation to the refined mesh.
                    # We already checked rel_u, rel_theta, |u|max, theta_min/max
                    # above, so do not reject purely because rel_mix/rel_p is large.
                    print0(
                        "restart-settle: ignoring pressure-dominated mixed update "
                        f"rel_mix={rel_update:.3e}, rel_p={candidate_diag['rel_p']:.3e}"
                    )

                trial_success = True
                copy_state(w_last_accepted, w)

            except RuntimeError as err:
                last_error = str(err)
                rejected_steps += 1
                local_retry += 1
                copy_state(w, w_n)
                copy_state(w_prev, w_n)

                dt = max(float(dt_min), float(dt) * float(dt_cut))
                print0(f"Rejected transient step {step + 1:04d}: {err}")
                print0(f"  -> rolling back to last accepted state and reducing dt to {dt:.3e}")

                if dt <= float(dt_min) + 1.0e-30:
                    status = "dt_underflow"
                    break
                if local_retry > int(max_retries_per_step):
                    status = "too_many_retries"
                    break

        if not trial_success:
            print0(f"Transient branch stopping with status={status}")
            if last_error is not None:
                print0(f"  last_error={last_error}")
            break

        copy_state(w_n, w_last_accepted)
        t += dt
        step += 1
        accepted_steps += 1

        row = {
            "step": step,
            "time": t,
            "dt": dt,
            "newton_iterations": int(n_newton) if n_newton is not None else -1,
            "rel_update": float(rel_update),
            "rel_p": float(candidate_diag.get("rel_p", float("nan"))),
            "rel_u": float(candidate_diag.get("rel_u", float("nan"))),
            "rel_theta": float(candidate_diag.get("rel_theta", float("nan"))),
            "candidate_u_max": float(candidate_diag.get("u_max", float("nan"))),
            "candidate_theta_min": float(candidate_diag.get("theta_min", float("nan"))),
            "candidate_theta_max": float(candidate_diag.get("theta_max", float("nan"))),
            "time_dim_s": _xdmf_time_seconds(t),
            "dt_dim_s": _xdmf_dt_seconds(dt),
        }
        row.update(_sample_probes(w_n))
        if diagnostic_every > 0 and (step % diagnostic_every == 0):
            row.update(_compute_integral_diagnostics(w_n))
        history.append(row)

        probe_str = ", ".join(
            f"{k}={v:.3e}" for k, v in row.items()
            if k.startswith("uy_") or k.startswith("theta_")
        )
        print0(
            f"Accepted transient step {step:04d}: rel_update={rel_update:.3e}, "
            f"newton_iterations={n_newton}, t={t:.6e}"
        )
        if probe_str:
            print0(f"  probes: {probe_str}")

        if history_csv_path:
            _append_history_csv(history_csv_path, row)

        regular_save = save_every > 0 and step % save_every == 0
        force_save_for_stop = stop_at_step is not None and step >= int(stop_at_step)

        if (
            (regular_save or force_save_for_stop) and
            sub_mesh_star is not None and sub_mesh_dim is not None and
            p_path and u_path and T_path
        ):
            p_star, u_star, theta = w_n.split(deepcopy=True)
            u_dim, p_dim, T_dim = dimensionalize_fields(
                sub_mesh_star, u_star, p_star, theta,
                scales.Uref_abe, scales.dTref, T_ambient,
                experiment.fluid.properties["rho"],
            )

            k_air = fenics.Constant(experiment.fluid.properties["k"])
            q_heat, q_mag = compute_heat_flux_dim(T_dim, k_air)
            q_out = T_path.split(".xdmf")[0] + f"_heatflux_transient_{step:05d}.xdmf"
            qmag_out = T_path.split(".xdmf")[0] + f"_heatflux_mag_transient_{step:05d}.xdmf"

            p_out = p_path.split(".xdmf")[0] + f"_transient_{step:05d}.xdmf"
            u_out = u_path.split(".xdmf")[0] + f"_transient_{step:05d}.xdmf"
            t_out = T_path.split(".xdmf")[0] + f"_transient_{step:05d}.xdmf"

            # --- Effective Grashof number diagnostic ---
            theta_max = float(global_vec_max(theta))
            theta_min = float(global_vec_min(theta))

            dT_eff = scales.dTref * max(theta_max, 0.0)

            props = experiment.fluid.properties
            g = float(props.get("g", 9.81))
            beta = float(props["beta"])
            nu = float(scales.nu)

            L_eff = float(scales.Lref)   # keep consistent with your reference Gr/Ra definition

            Gr_eff = g * beta * dT_eff * L_eff**3 / (nu**2)
            Ra_eff = Gr_eff * float(scales.Pr)

            print0(
                f"  snapshot diagnostics: "
                f"theta_min={theta_min:.6e}, theta_max={theta_max:.6e}, "
                f"dT_eff={dT_eff:.6e} K, "
                f"Gr_eff={Gr_eff:.6e}, Ra_eff={Ra_eff:.6e}"
            )

            save_experiment(p_out, sub_mesh_dim, [p_dim], time_value=_xdmf_time_seconds(t))
            save_experiment(u_out, sub_mesh_dim, [u_dim], time_value=_xdmf_time_seconds(t))
            save_experiment(t_out, sub_mesh_dim, [T_dim], time_value=_xdmf_time_seconds(t))
            save_experiment(q_out, sub_mesh_dim, [q_heat], time_value=_xdmf_time_seconds(t))
            save_experiment(qmag_out, sub_mesh_dim, [q_mag], time_value=_xdmf_time_seconds(t))

            plane_fluxes = compute_horizontal_plane_heat_fluxes(
                u_dim=u_dim,
                T_dim=T_dim,
                sub_mesh_dim=sub_mesh_dim,
                experiment=experiment,
                y_planes_m=(0.01, 0.02, 0.04, 0.08),
                T_ref=T_ambient,
                nx=400,
                half_domain_symmetric=True,
            )

            flux_row = {
                "step": step,
                "time": t,
                "dt": dt,
            }
            flux_row.update(plane_fluxes)

            append_plane_flux_csv(
                os.path.join(os.path.dirname(T_path), "plane_fluxes.csv"),
                flux_row
            )

            checkpoint_dir = os.path.join(os.path.dirname(T_path), "restart_checkpoint")
            save_restart_checkpoint(
                checkpoint_dir=checkpoint_dir,
                mesh_star=sub_mesh_star,
                w_n=w_n,
                step=step,
                time_value=t,
                dt_value=dt,
            )

            if sub_ft_dim is not None and sub_ds_dim is not None:
                try:
                    _,_, biots = biot_wrap(
                        sub_mesh=sub_mesh_dim,
                        sub_ft=sub_ft_dim,
                        sub_ds=sub_ds_dim,
                        T_air_dim=T_dim,
                        qn_air=qn_air,
                        scales=scales,
                        T_ref=T_ambient,
                        k_wire=experiment.wire.properties["k"],
                        wire_diameter=experiment.dimensions.wire.diameter,
                        characteristic_length="radius",
                        return_local_field=True
                    )
                    print0(f"Biot number stats: min={float(global_vec_min(biots)):.6e}, max={float(global_vec_max(biots)):.6e}")
                except Exception as err:
                    print0(f"Biot diagnostic skipped at step {step:04d}: {err}")

        if stop_at_step is not None and step >= int(stop_at_step):
            status = "stop_at_step_reached"
            print0(
                f"Transient stopping criterion satisfied: reached absolute step "
                f"{int(stop_at_step)}."
            )
            break

        is_steady, max_drift = _statistically_steady(history)
        if is_steady and stop_at_step is None:
            status = "statistically_steady"
            print0(
                f"Transient stopping criterion satisfied: statistically steady "
                f"(max window drift={max_drift:.3e})."
            )
            break

        _, u_star, theta = w_n.split(deepcopy=True)
        dt_cfl = cfl_limited_dt(
            sub_mesh_star, u_star,
            cfl_target=1.0,
            safety=0.9,
            dt_min=dt_min,
            dt_max=dt_max
        )
        
        in_restart_settle_after_accept = (
            bool(restart_recovered)
            and restart_step is not None
            and step <= int(restart_step) + int(restart_settle_steps)
        )

        if in_restart_settle_after_accept:
            # During the restart-settling window, do not grow dt.
            # Let the migrated state relax onto the new mesh/discretization first.
            if rel_update >= float(rel_update_hard):
                dt = max(float(dt_min), float(dt) * float(dt_hard_cut))
            else:
                dt = min(float(dt), float(dt_max))
        else:
            if n_newton is not None and n_newton <= int(newton_easy_iters) and rel_update <= float(rel_update_easy):
                dt = min(float(dt_max), float(dt) * float(dt_growth))
            elif n_newton is not None and (n_newton >= int(newton_hard_iters) or rel_update >= float(rel_update_hard)):
                dt = max(float(dt_min), float(dt) * float(dt_hard_cut))
            else:
                dt = min(float(dt), float(dt_max))

        dt = min(dt_cfl, dt)
        
    if stop_at_step is not None and step >= int(stop_at_step) and status == "transient_complete":
        status = "stop_at_step_reached"
    if step >= int(step_max) and status == "transient_complete":
        status = "step_limit_reached"
    if t >= float(t_end) and status == "transient_complete":
        status = "final_time_reached"

    return w, {
        "status": status,
        "n_steps": step,
        "accepted_steps": accepted_steps,
        "rejected_steps": rejected_steps,
        "final_dt": dt,
        "final_time": t,
        "history": history,
    }


def solve_abe_steady_from_loaded_checkpoint(
    experiment: Experiment,
    W: fenics.FunctionSpace,
    w: fenics.Function,
    w_n: fenics.Function,
    psi_p,
    psi_u,
    psi_T,
    mu,
    kappa,
    f_b,
    T_c,
    T_air_bc,
    sub_dx,
    sub_ds,
    sub_ft,
    qn_air,
    sub_mesh_star,
    sub_mesh_dim,
    scales,
    T_ambient: float,
    rho_air: float,
    p_path: str,
    u_path: str,
    T_path: str,
    checkpoint_meta: dict,
    SUPG: bool = False,
):
    """
    Load state is assumed already copied into both w and w_n.
    This solves the steady residual only:
        no dt
        no u_n
        no T_n
        no pseudo-time terms
    """

    boundary_conditions = set_bcs(
        W,
        sub_ft,
        T_air_bc,
        T_c,
        experiment,
        scales,
    )

    # Ensure current Newton iterate starts exactly from accepted restart state.
    copy_state(w, w_n)

    print0("Building full steady residual from checkpoint initial guess...")
    F_steady, JF_steady = build_nonlinear_ABE_problem(
        W=W,
        w=w,
        psi_p=psi_p,
        psi_u=psi_u,
        psi_T=psi_T,
        mu=mu,
        kappa=kappa,
        f_b=f_b,
        sub_dx=sub_dx,
        sub_ds=sub_ds,
        qn_air=qn_air,
        buoyancy_scale=1.0,
        qn_scale=1.0,
        include_convection=True,
        convection_scale=1.0,
        SUPG=SUPG,
        fEc=fenics.Constant(scales.fEc_abe)
    )

    try:
        print0("Trying direct steady Newton from transient checkpoint...")
        w, n_iter, converged = base_solver(
            F_steady,
            w,
            boundary_conditions,
            JF_steady,
            relaxation=0.7,
            maxit=300,
            atol=1.0e-9,
            rtol=1.0e-8,
            return_meta=True,
        )

        print0(
            f"Direct steady Newton converged={converged}, "
            f"iterations={n_iter}"
        )
    except RuntimeError as direct_err:
        print0(f"Direct steady Newton failed: {direct_err}")
        print0("Retrying with damped relaxation values...")

        last_err = direct_err
        ok = False

        for relaxation in (0.5, 0.3, 0.15):
            copy_state(w, w_n)

            try:
                print0(f"  retry steady Newton with relaxation={relaxation:.2f}")
                w, n_iter, converged = base_solver(
                    F_steady,
                    w,
                    boundary_conditions,
                    JF_steady,
                    relaxation=relaxation,
                    maxit=300,
                    atol=1.0e-9,
                    rtol=1.0e-8,
                    return_meta=True,
                )

                print0(
                    f"Direct steady Newton converged={converged}, "
                    f"iterations={n_iter}"
                )
                ok = True
                break
            except RuntimeError as err:
                last_err = err
                print0(f"  retry failed: {err}")

        if not ok:
            raise RuntimeError(
                "Steady Newton from transient checkpoint failed for all relaxation attempts."
            ) from last_err

    copy_state(w_n, w)

    print0("Steady Newton accepted. Saving dimensional fields...")

    p_star, u_star, theta = w.split(deepcopy=True)

    u_dim, p_dim, T_dim = dimensionalize_fields(
        sub_mesh_star,
        u_star,
        p_star,
        theta,
        scales.Uref_abe,
        scales.dTref,
        T_ambient,
        rho_air,
    )
    step = int(checkpoint_meta.get("step", 0))
    k_air = fenics.Constant(experiment.fluid.properties["k"])
    q_heat, q_mag = compute_heat_flux_dim(T_dim, k_air)
    q_out = T_path.split(".xdmf")[0] + f"_heatflux_final_steady_{step:05d}.xdmf"
    qmag_out = T_path.split(".xdmf")[0] + f"_heatflux_mag_final_steady_{step:05d}.xdmf"

    p_out = p_path.split(".xdmf")[0] + f"_final_steady_{step:05d}.xdmf"
    u_out = u_path.split(".xdmf")[0] + f"_final_steady_{step:05d}.xdmf"
    t_out = T_path.split(".xdmf")[0] + f"_final_steady_{step:05d}.xdmf"

    # --- Effective Grashof number diagnostic ---
    theta_max = float(global_vec_max(theta))
    theta_min = float(global_vec_min(theta))

    dT_eff = scales.dTref * max(theta_max, 0.0)

    props = experiment.fluid.properties
    g = float(props.get("g", 9.81))
    beta = float(props["beta"])
    nu = float(scales.nu)

    L_eff = float(scales.Lref)   # keep consistent with your reference Gr/Ra definition

    Gr_eff = g * beta * dT_eff * L_eff**3 / (nu**2)
    Ra_eff = Gr_eff * float(scales.Pr)

    print0(
        f"  snapshot diagnostics: "
        f"theta_min={theta_min:.6e}, theta_max={theta_max:.6e}, "
        f"dT_eff={dT_eff:.6e} K, "
        f"Gr_eff={Gr_eff:.6e}, Ra_eff={Ra_eff:.6e}"
    )

    J_dim = compute_entropy_flux_dim(
        mesh=sub_mesh_dim,
        u_dim=u_dim,
        T_dim=T_dim,
        rho=experiment.fluid.properties["rho"],
        cp=experiment.fluid.properties["cp"],
        k=experiment.fluid.properties["k"],
        T_inf=T_ambient,
        degree=1,
        family="DG",
    )
    J_out = T_path.split(".xdmf")[0] + f"_entropy_flux_transient_{step:05d}.xdmf"
    Lref_dim = float(scales.Lref)
    plane_fluxes = compute_horizontal_plane_heat_fluxes(
        u_dim=u_dim,
        T_dim=T_dim,
        sub_mesh_dim=sub_mesh_dim,
        experiment=experiment,
        y_planes_m=(0.01, 0.02, 0.04, 0.08),
        T_ref=T_ambient,
        nx=400,
        half_domain_symmetric=True,
    )

    flux_row = {
        "step": step,
        "time": -1.0,  # indicate steady state
        "dt": -1.0,    # indicate steady state
    }
    flux_row.update(plane_fluxes)

    append_plane_flux_csv(
        os.path.join(os.path.dirname(T_path), "plane_fluxes.csv"),
        flux_row
    )
    stem = f"steady_from_transient_step_{int(checkpoint_meta.get('step', 0)):05d}"

    p_out = p_path.split(".xdmf")[0] + f"_{stem}.xdmf"
    u_out = u_path.split(".xdmf")[0] + f"_{stem}.xdmf"
    T_out = T_path.split(".xdmf")[0] + f"_{stem}.xdmf"

    save_experiment(p_out, sub_mesh_dim, [p_dim])
    save_experiment(u_out, sub_mesh_dim, [u_dim])
    save_experiment(T_out, sub_mesh_dim, [T_dim])
    save_experiment(q_out, sub_mesh_dim, [q_heat])
    save_experiment(J_out, sub_mesh_dim, [J_dim])
    

    steady_checkpoint_dir = os.path.join(
        os.path.dirname(T_path),
        "steady_from_transient_checkpoint",
    )

    save_restart_checkpoint(
        checkpoint_dir=steady_checkpoint_dir,
        mesh_star=sub_mesh_star,
        w_n=w_n,
        step=int(checkpoint_meta.get("step", 0)),
        time_value=float(checkpoint_meta.get("time", 0.0)),
        dt_value=0.0,
    )

    print0(f"Saved steady pressure:    {p_out}")
    print0(f"Saved steady velocity:    {u_out}")
    print0(f"Saved steady temperature: {T_out}")
    print0(f"Saved steady checkpoint:  {steady_checkpoint_dir}")

    return w
