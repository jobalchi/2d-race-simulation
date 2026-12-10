"""Default controller parameters for head-to-head simulations."""

from vehicle_simulation.dynamics.default_configs import dt

from .controller_types import MPCCApproxFullModelParams, NLMPCParams


N = 10
width = 0.75

mpcc_ego_params = MPCCApproxFullModelParams(
    dt=dt,
    all_tracks=True,
    optlevel=2,

    N=N,
    Qc=50,
    Ql=500.0,
    Q_theta=200.0,
    Q_xref=0.0,
    R_d=2.0,
    R_delta=20.0,

    slack=True,
    l_cs=5,
    Q_cs=2.0,
    Q_vmax=200.0,
    vlong_max_soft=1.4,
    Q_ts=500.0,
    Q_cs_e=8.0,
    l_cs_e=35.0,

    u_a_max=0.55,
    vx_max=1.6,
    u_a_min=-1,
    u_steer_max=0.435,
    u_steer_min=-0.435,
    u_a_rate_max=10,
    u_a_rate_min=-10,
    u_steer_rate_max=2,
    u_steer_rate_min=-2
)

gp_mpcc_ego_params = mpcc_ego_params.copy()

mpcc_tv_params = MPCCApproxFullModelParams(
    dt=dt,
    all_tracks=True,
    optlevel=2,

    N=N,
    Qc=75,
    Ql=500.0,
    Q_theta=30.0,
    Q_xref=0.0,
    R_d=5.0,
    R_delta=25.0,

    slack=True,
    l_cs=10,
    Q_cs=2.0,
    Q_vmax=200.0,
    vlong_max_soft=1.0,
    Q_ts=500.0,
    Q_cs_e=8.0,
    l_cs_e=35.0,

    u_a_max=0.45,
    vx_max=1.3,
    u_a_min=-1,
    u_steer_max=0.435,
    u_steer_min=-0.435,
    u_a_rate_max=10,
    u_a_rate_min=-10,
    u_steer_rate_max=2,
    u_steer_rate_min=-2
)

mpcc_tv_block_params = mpcc_tv_params.copy()
mpcc_tv_block_params.Qc = 50.0
mpcc_tv_block_params.Q_xref = 500.0

nl_mpc_params = NLMPCParams(
        dt=dt,
        optlevel=2,
        slack=False,

        N=N,
        Q=[10.0, 0.2, 1, 15, 0.0, 25.0],
        R=[0.1, 0.1],
        Q_f=[10.0, 0.2, 1, 17.0, 0.0, 1.0],
        R_d=[5.0, 5.0],
        Q_s=0.0,
        l_s=50.0,

        x_tran_max=width/2,
        x_tran_min=-width/2,
        u_steer_max=0.3,
        u_steer_min=-0.3,
        u_a_max=1.0,
        u_a_min=-2.2,
        u_steer_rate_max=2,
        u_steer_rate_min=-2,
        u_a_rate_max=1.0,
        u_a_rate_min=-1.0
    )
