import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from bs_core import bs_call, heat_kernel_call

st.set_page_config(page_title="Volatility and the Black-Scholes PDE", layout="wide")

BLUE = "#0B5ED7"
BLACK = "#111111"
LIGHT = "#7AA7E8"
plt.rcParams["axes.prop_cycle"] = plt.cycler(color=[BLUE, BLACK, LIGHT])
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.size"] = 12

# Blue / white / black theme, Times New Roman, larger text.
st.markdown(
    """
    <style>
    .stApp { background: #FFFFFF; font-family: "Times New Roman", Times, serif; }
    h1, h2, h3, h4, .stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown td, .stMarkdown th,
    label, input, [data-testid="stCaptionContainer"], [data-testid="stWidgetLabel"] p,
    [data-testid="stMetricValue"], [data-testid="stMetricLabel"] p, [data-testid="stAlert"] p,
    button p, button[data-baseweb="tab"] p { font-family: "Times New Roman", Times, serif !important; }

    /* text about 50% larger than Streamlit's default 16px */
    .stMarkdown p, .stMarkdown li { font-size: 1.5rem !important; line-height: 1.5; }
    .stMarkdown td, .stMarkdown th { font-size: 1.25rem !important; }
    [data-testid="stAlert"] p { font-size: 1.45rem !important; }
    [data-testid="stCaptionContainer"] { font-size: 1.2rem !important; }
    [data-testid="stCaptionContainer"] p { font-size: 1.2rem !important; }
    [data-testid="stWidgetLabel"] p { font-size: 1.2rem !important; }
    input { font-size: 1.3rem !important; }
    .stButton button p { font-size: 1.25rem !important; }
    [data-testid="stMetricLabel"] p { font-size: 1.2rem !important; }
    [data-testid="stMetricValue"] { font-size: 2.3rem !important; }
    h1 { font-size: 3rem !important; }
    h2 { font-size: 2.3rem !important; }
    h3 { font-size: 1.9rem !important; }
    .katex { font-size: 1.1em !important; }

    h1, h2, h3, h4 { color: #0B5ED7 !important; }
    .stMarkdown p, .stMarkdown li, .stMarkdown td, .stMarkdown th,
    label, [data-testid="stCaptionContainer"], [data-testid="stWidgetLabel"] p { color: #111111 !important; }
    button[data-baseweb="tab"] p { font-size: 1.5rem !important; font-weight: 700; color: #111111 !important; }
    button[data-baseweb="tab"][aria-selected="true"] p { color: #0B5ED7 !important; }
    div[data-baseweb="tab-highlight"] { background-color: #0B5ED7 !important; height: 3px; }
    [data-testid="stMetricValue"] { color: #0B5ED7 !important; }
    [data-testid="stMetricLabel"] p { color: #111111 !important; }
    div[data-testid="stAlert"] { background: #EAF2FF !important; border-left: 4px solid #0B5ED7; }
    div[data-testid="stAlert"] * { color: #111111 !important; }
    .stButton button { background: #0B5ED7; color: #FFFFFF; border: none; }
    .stButton button:hover { background: #084298; color: #FFFFFF; }
    </style>
    """,
    unsafe_allow_html=True,
)

# The page "buttons" are headers across the top of the app.
tab_intro, tab_methods, tab_sim = st.tabs(
    ["1. Introduction", "2. Methods Used", "3. Simulation"]
)

with tab_intro:

    st.title("How Volatility Changes a European Call's Value")
    st.caption("MAT 3880 Final Project | Mariame Aghailas | 12/02/2026")

    # ------------------------------------------------------------------
    # INTRODUCTION
    # ------------------------------------------------------------------
    st.header("Introduction")
    st.info(
        "**Question:** How does volatility change a European call's value, "
        "especially near the strike price?"
    )

    st.subheader("European Call")
    st.markdown(
        "A call option gives the owner the right to buy an asset at a fixed price $K$ "
        "(the strike) at the expiration time $T$. If the asset price $S$ is above $K$, the owner "
        "gains $S-K$. Otherwise the payoff is $0$:"
    )
    st.latex(r"C(S,T) = \max(S-K,\,0)")
    st.markdown(
        "This payoff has a sharp corner at $S=K$. The question is how volatility "
        "changes the option's value near that corner."
    )

    st.subheader("Black-Scholes PDE")
    st.markdown("Before expiration, the option's value $V(S,t)$ satisfies [3, 4]")
    st.latex(r"V_t + \tfrac{1}{2}\sigma^2 S^2 V_{SS} + rS\,V_S - rV = 0")
    st.markdown(
        "- $V_t$: how the value changes as time passes.\n"
        "- $\\tfrac12\\sigma^2S^2V_{SS}$: random price movement. It acts like diffusion and grows with $\\sigma$.\n"
        "- $rS\\,V_S$: the asset growing at the risk-free rate $r$ (drift).\n"
        "- $-rV$: discounting, since money later is worth less today."
    )

    st.subheader("Symbols")
    st.markdown(
        "| Symbol | Meaning | Units |\n"
        "|---|---|---|\n"
        "| $S$ | asset price | dollars |\n"
        "| $t,\\ T$ | current time, expiration time | years |\n"
        "| $V(S,t)$ | option value ($C$ for a call) | dollars |\n"
        "| $K$ | strike price | dollars |\n"
        "| $r$ | risk-free interest rate | per year |\n"
        "| $\\sigma$ | volatility | per square root of a year |"
    )

    st.subheader("Assumptions")
    st.markdown(
        "- No dividends and no transaction costs.\n"
        "- Constant $r$ and $\\sigma$.\n"
        "- No arbitrage (no risk-free profit).\n"
        "- **Limitation:** real volatility is not constant, so the model is only an approximation."
    )

    # ------------------------------------------------------------------
    # DERIVATION
    # ------------------------------------------------------------------
    st.header("Derivation")
    st.markdown(
        "The coefficients $S^2$ and $S$ depend on $S$, which makes the PDE hard to solve. "
        "We change variables until it becomes the heat equation, which has constant coefficients. "
        "This uses the **chain rule**, the **product rule** and **substitution**. "
        "We follow the route given in the course assignment [4]. Kohn's notes [2] reach the heat equation "
        "with a different time scaling."
    )

    st.subheader("Variables")
    st.latex(
        r"x=\ln\!\left(\frac{S}{K}\right),\qquad \tau=T-t,\qquad "
        r"D=\frac{\sigma^2}{2},\qquad a=r-D"
    )
    st.markdown("$\\tau$ is the time remaining. Let $w$ be the same option value in the new variables:")
    st.latex(r"V(S,t)=w\bigl(\ln(S/K),\,T-t\bigr)")

    # ---------------- Step 1 ----------------
    st.subheader("Step 1: Log Price")
    st.markdown("We need $\\partial x/\\partial S=1/S$ and $\\partial \\tau/\\partial t=-1$ (the others are $0$).")

    st.markdown("**Chain rule** for $V_t$ and $V_S$:")
    st.latex(
        r"V_t=w_\tau\frac{\partial \tau}{\partial t}=-w_\tau,\qquad "
        r"V_S=w_x\frac{\partial x}{\partial S}=\frac{w_x}{S}"
    )
    st.markdown("**Product rule** for $V_{SS}$. Write $V_S=w_x\\cdot S^{-1}$:")
    st.latex(
        r"V_{SS}=\underbrace{\frac{w_{xx}}{S}}_{\text{chain rule on }w_x}\cdot S^{-1}"
        r"+w_x\cdot\bigl(-S^{-2}\bigr)=\frac{w_{xx}-w_x}{S^{2}}"
    )
    st.info("The extra $-w_x$ comes from the product rule, since $1/S$ also changes with $S$.")

    st.markdown("**Substitution** into the PDE:")
    st.latex(
        r"-w_\tau+\tfrac12\sigma^2S^2\cdot\frac{w_{xx}-w_x}{S^2}"
        r"+rS\cdot\frac{w_x}{S}-rw=0"
    )
    st.markdown(
        "The $S^2$ and $S$ cancel. This is why we use log price: the coefficients become constant. "
        "Collecting terms with $D=\\sigma^2/2$ and $a=r-D$:"
    )
    st.latex(r"\boxed{\,w_\tau = D\,w_{xx}+a\,w_x-r\,w\,}")
    st.markdown("This is close to the heat equation, but it still has a drift term $a\\,w_x$ and a discount term $-rw$.")

    # ---------------- Step 2 ----------------
    st.subheader("Step 2: Heat Equation")
    st.markdown("Shift the position and rescale the value to remove both terms:")
    st.latex(r"y=x+a\tau,\qquad u(y,\tau)=e^{r\tau}\,w(y-a\tau,\;\tau)")
    st.markdown(
        "**Product rule and chain rule** for $u_\\tau$. At fixed $y$, $x=y-a\\tau$ changes with $\\tau$ "
        "($\\partial x/\\partial\\tau=-a$):"
    )
    st.latex(
        r"u_\tau=r\,e^{r\tau}w+e^{r\tau}\bigl(-a\,w_x+w_\tau\bigr)"
        r"=e^{r\tau}\bigl(rw-a\,w_x+D\,w_{xx}+a\,w_x-rw\bigr)=e^{r\tau}D\,w_{xx}"
    )
    st.markdown("The $rw$ and $a\\,w_x$ terms cancel. For the space derivative, $\\partial x/\\partial y=1$, so $u_{yy}=e^{r\\tau}w_{xx}$. Therefore")
    st.latex(r"\boxed{\,u_\tau = D\,u_{yy}\,}")
    st.success("This is the heat equation with diffusion coefficient $D=\\sigma^2/2$.")
    st.markdown("At $\\tau=0$ the payoff becomes the starting condition:")
    st.latex(r"u(y,0)=K\max\!\bigl(e^{y}-1,\,0\bigr)")

    # ---------------- Meaning ----------------
    st.subheader("Meaning")
    st.markdown(
        "- The payoff is known at expiration, where $\\tau=0$, so it is the starting condition of the heat equation.\n"
        "- $D=\\sigma^2/2$ controls how fast the payoff's corner smooths out. Doubling $\\sigma$ makes $D$ four times larger.\n"
        "- The heat equation on the whole line is solved with Fourier transforms (course text [5], Section 7.4). See Methods Used.\n"
        "- To get the option value back:"
    )
    st.latex(
        r"V(S,t)=e^{-r\tau}\,u\!\left(\ln\frac{S}{K}+a\tau,\;\tau\right),\qquad \tau=T-t"
    )

    st.subheader("Summary")
    st.markdown(
        "| Stage | Equation | What changed |\n"
        "|---|---|---|\n"
        "| Original | $V_t+\\tfrac12\\sigma^2S^2V_{SS}+rSV_S-rV=0$ | coefficients depend on $S$ |\n"
        "| After Step 1 | $w_\\tau=Dw_{xx}+aw_x-rw$ | constant coefficients |\n"
        "| After Step 2 | $u_\\tau=Du_{yy}$ | drift and discounting removed |"
    )


with tab_methods:

    st.title("Methods Used")
    st.caption("MAT 3880 Final Project | Mariame Aghailas | 12/02/2026")

    # ------------------------------------------------------------------
    st.header("Question")
    st.info(
        "**Question:** How does volatility change a European call's value, "
        "especially near the strike price?"
    )
    st.markdown(
        "We compare the same call under two volatilities, $\\sigma_1<\\sigma_2$, and change nothing else. "
        "The difference is"
    )
    st.latex(r"\Delta C(S)=C(S;\sigma_2)-C(S;\sigma_1)")
    st.markdown(
        "Its sign shows the direction of the change, its height shows the size, "
        "and its peak shows where the change is biggest."
    )

    # ------------------------------------------------------------------
    st.header("Solving the Problem")
    st.markdown("In terms of the time remaining $\\tau=T-t$, the PDE is")
    st.latex(r"V_\tau=\tfrac12\sigma^2S^2V_{SS}+rS\,V_S-rV,\qquad S>0,\ \tau>0")
    st.markdown("For a call we need a starting condition and two edge conditions [1, 3]:")
    st.latex(
        r"C(S,0)=\max(S-K,0),\qquad C(0,\tau)=0,\qquad "
        r"C(S,\tau)\approx S-Ke^{-r\tau}\ \ (S\ \text{large})"
    )
    st.markdown(
        "- **Start ($\\tau=0$):** at expiration the call is worth its payoff.\n"
        "- **$S=0$:** a worthless asset never rises above $K$, so the call is worth $0$.\n"
        "- **Large $S$:** the call will almost surely be used, so it is worth $S$ minus the discounted strike.\n"
        "- **Whole line:** in log price, $S$ from $0$ to $\\infty$ becomes $x$ from $-\\infty$ to $\\infty$, "
        "so we solve the whole-line heat equation and do not need to cut the domain off at a finite price."
    )

    fig, ax = plt.subplots(figsize=(7, 3.6))
    Kd, rd, td = 100.0, 0.05, 1.0
    Sg = np.linspace(0, 200, 400)
    ax.plot(Sg, np.maximum(Sg - Kd, 0), "k-", lw=2, label=r"payoff $\max(S-K,0)$ at $\tau=0$")
    ax.plot(Sg, np.maximum(Sg - Kd * np.exp(-rd * td), 0), "--", lw=2,
            label=r"large-$S$ line $S-Ke^{-r\tau}$ (here $\tau=1$)")
    ax.plot([0], [0], "ko", ms=8)
    ax.annotate("C(0, tau) = 0", (0, 0), textcoords="offset points", xytext=(8, 14))
    ax.axvline(Kd, color="gray", lw=1, ls=":")
    ax.set(xlabel="Asset price S ($)", ylabel="Call value ($)",
           title="Payoff and edge behavior (K = 100, r = 0.05)")
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig)

    st.subheader("Controlled Comparison")
    st.markdown(
        "| Held fixed | Changed |\n"
        "|---|---|\n"
        "| $K=100$, $r=0.05$, $\\tau=1$ year | $\\sigma=0.20$ versus $\\sigma=0.40$ |"
    )

    # ------------------------------------------------------------------
    st.header("Approach")
    st.markdown(
        "1. Fix the call, $K$, $r$ and $\\tau$.\n"
        "2. Solve the heat equation for both volatilities (Method A).\n"
        "3. Compute $\\Delta C(S)$ and find where its peak is.\n"
        "4. Check the numbers against the Black-Scholes formula."
    )

    # ------------------------------------------------------------------
    st.header("Predictions")
    st.markdown(
        "**1. A larger $\\sigma$ raises the call's value.** The owner's loss is capped at $0$ but the gain "
        "has no limit, so more price movement helps. In the PDE, the term $\\tfrac12\\sigma^2S^2V_{SS}$ "
        "pushes the value up where the curve bends upward.\n\n"
        "**2. The change is biggest near the strike.** In the heat equation, the payoff's corner "
        "smooths out like a temperature spike. Far from $K$ the payoff is a straight line, which "
        "barely changes. A larger $D$ smooths faster."
    )

    # ------------------------------------------------------------------
    st.header("Simulation Methods")

    st.subheader("Method A: Heat Equation Solution")
    st.markdown("After the transformation in Section 1, we have the heat equation on the whole line:")
    st.latex(r"u_\tau = D\,u_{yy},\qquad -\infty<y<\infty,\quad u(y,0)=K\max\!\bigl(e^{y}-1,\,0\bigr)")
    st.markdown(
        "The course text solves this with Fourier transforms [5, Example 7.4.4]. The solution is the starting "
        "condition combined with the heat kernel (Eq. 7.27, with $k=D$ and $t=\\tau$):"
    )
    st.latex(
        r"u(y,\tau)=\frac{1}{2\sqrt{\pi D\tau}}\int_{-\infty}^{\infty}K\max\!\bigl(e^{z}-1,\,0\bigr)\,"
        r"e^{-(y-z)^2/(4D\tau)}\,dz"
    )
    st.markdown(
        "The heat kernel is a bell curve of width about $\\sigma\\sqrt{\\tau}$, so a larger $\\sigma$ spreads it wider "
        "and smooths the corner more. The payoff is $0$ for $z<0$, so the integral starts at $z=0$. "
        "We compute it with software. Then we convert back to the option value:"
    )
    st.latex(r"V(S,t)=e^{-r\tau}\,u\!\left(\ln\frac{S}{K}+a\tau,\;\tau\right)")

    st.subheader("Method B: Exact Formula")
    st.markdown("The Black-Scholes formula [3] gives the exact call value. We use it only to check Method A:")
    st.latex(
        r"C=S\,N(d_1)-Ke^{-r\tau}N(d_2),\quad d_1=\frac{\ln(S/K)+(r+\sigma^2/2)\tau}{\sigma\sqrt\tau},\quad d_2=d_1-\sigma\sqrt\tau"
    )
    st.markdown("$N$ is the standard normal cumulative distribution function.")

    st.subheader("Checks")
    st.markdown(
        "- **Accuracy:** compare Method A with Method B at several prices. The error should be small.\n"
        "- **Starting condition:** as $\\tau\\to0$ the value should approach the payoff."
    )


with tab_sim:

    st.title("Simulation")
    st.caption("MAT 3880 Final Project | Mariame Aghailas | 12/02/2026")

    st.markdown(
        "In order to better model this question, a simulation is useful in order to provide "
        "insight as to how exactly these changes in volatility affect the payoff."
    )

    # ------------------------------------------------------------------
    # DEFAULT INPUT
    # ------------------------------------------------------------------
    st.header("Default Input")
    st.markdown(
        "- $K = 100$\n"
        "- $r = 0.05$\n"
        "- $\\tau = 1$\n"
        "- $\\sigma_1 = 0.20$\n"
        "- $\\sigma_2 = 0.40$"
    )

    # ------------------------------------------------------------------
    # INPUTS (unchanged)
    # ------------------------------------------------------------------
    st.header("Inputs")
    st.caption("Click **+** or **−** on a box to change it by one step. Each box has a fixed range.")

    DEFAULTS = {"K": 100.0, "r": 0.05, "tau": 1.0, "sig1": 0.20, "sig2": 0.40,
                "n": 4000}
    for k, v in DEFAULTS.items():
        st.session_state.setdefault("sim_" + k, v)
    # keep sigma 2 above sigma 1
    if st.session_state["sim_sig2"] < st.session_state["sim_sig1"] + 0.05 - 1e-9:
        st.session_state["sim_sig2"] = round(st.session_state["sim_sig1"] + 0.05, 2)

    def reset_defaults():
        for k, v in DEFAULTS.items():
            st.session_state["sim_" + k] = v

    with st.container(border=True):
        st.markdown("**Option inputs** (change these to answer the question)")
        a, b, c = st.columns(3)
        K = a.number_input("Strike K ($), step 5", min_value=80.0, max_value=120.0, step=5.0,
                           format="%.0f", key="sim_K")
        r = b.number_input("Risk-free rate r, step 0.01", min_value=0.0, max_value=0.10, step=0.01,
                           format="%.2f", key="sim_r")
        tau = c.number_input("Time remaining tau (years), step 0.25", min_value=0.25, max_value=2.0,
                             step=0.25, format="%.2f", key="sim_tau")
        d, e = st.columns(2)
        sig1 = d.number_input("Lower volatility sigma 1, step 0.05", min_value=0.05, max_value=0.40,
                              step=0.05, format="%.2f", key="sim_sig1")
        sig2 = e.number_input("Higher volatility sigma 2, step 0.05", min_value=round(sig1 + 0.05, 2),
                              max_value=0.60, step=0.05, format="%.2f", key="sim_sig2")

    with st.container(border=True):
        st.markdown("**Numerical setting** (leave at the default unless you are testing accuracy)")
        n_pts = st.number_input("Integration points n, step 1000", min_value=1000, max_value=8000,
                                step=1000, key="sim_n")
        st.caption("n is the number of points used by the computer to evaluate the heat-kernel integral.")

    st.button("Reset to defaults", on_click=reset_defaults)

    # ------------------------------------------------------------------
    # COMPUTATION (heat-kernel solution from the course text)
    # ------------------------------------------------------------------
    @st.cache_data
    def solve(K, r, tau, sigma, n):
        S_grid = np.linspace(0.0, 200.0, 801)          # fixed window: S from 0 to 200
        V = np.zeros_like(S_grid)                       # C(0, tau) = 0 (boundary condition)
        V[1:] = heat_kernel_call(S_grid[1:], K, tau, r, sigma, n=int(n))
        return S_grid, V

    S, V1 = solve(K, r, tau, sig1, n_pts)
    _, V2 = solve(K, r, tau, sig2, n_pts)
    E1 = bs_call(S, K, tau, r, sig1)
    E2 = bs_call(S, K, tau, r, sig2)
    dC = V2 - V1

    X_MAX = 200.0                      # fixed plotting window: S from 0 to 200, centre = 100
    win = S <= X_MAX
    near = (S >= 0.5 * K) & (S <= 1.5 * K)
    i_peak = int(np.argmax(np.where(win, dC, -np.inf)))
    iK = int(np.argmin(np.abs(S - K)))
    max_err = float(max(np.abs(V1 - E1)[near].max(), np.abs(V2 - E2)[near].max()))

    def style_axes(ax, ymin, ymax, title, ylabel):
        ax.set_xlim(0, X_MAX)
        ax.set_ylim(ymin, ymax)
        ax.set_xticks(np.arange(0, X_MAX + 1, 20))
        ax.set_xlabel("Asset price S ($)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3)

    # ------------------------------------------------------------------
    # RESULTS
    # ------------------------------------------------------------------
    st.header("Results")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("C(K), sigma 1", f"${V1[iK]:.3f}")
    m2.metric("C(K), sigma 2", f"${V2[iK]:.3f}")
    m3.metric("Largest change in value", f"${dC[i_peak]:.3f}", f"at S = {S[i_peak]:.1f}", delta_color="off")
    m4.metric("Largest error vs formula", f"${max_err:.6f}")

    # ----- Payoff and call value -----
    st.subheader("Payoff and call value for the two volatilities")
    fig1, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(S[win], np.maximum(S[win] - K, 0), ":", color=LIGHT, lw=3,
            label="Payoff at expiry  C(S, T) = max(S - K, 0)")
    ax.plot(S[win], V1[win], "-", color=BLUE, lw=2.5,
            label=rf"Option value  C(S, $\tau$),  $\sigma_1$ = {sig1:.2f}")
    ax.plot(S[win], V2[win], "--", color=BLACK, lw=2.5,
            label=rf"Option value  C(S, $\tau$),  $\sigma_2$ = {sig2:.2f}")
    ax.axvline(K, color="gray", lw=1.2)
    ax.text(K, 146, f" strike K = {K:g}", va="top", ha="left", fontsize=10.5, color="gray")
    style_axes(ax, 0, 150, f"Heat-equation solution  (K = {K:g},  r = {r:.2f},  tau = {tau:.2f} yr)", "Call value ($)")
    ax.legend(loc="upper left", fontsize=10.5, framealpha=0.95)
    fig1.tight_layout()
    st.pyplot(fig1, clear_figure=True)
    st.markdown(
        "**Findings:** The payoff function $C(S,T)$ is a flat line that bends up at the strike. "
        "Both option-value curves $C(S,\\tau)$ sit above it and round off its corner. "
        "The higher-volatility curve is above the lower one."
    )

    # ----- Change in value -----
    st.subheader("Change in value caused by volatility")
    fig2, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(S[win], dC[win], "-", color=BLUE, lw=2.5,
            label=r"Change  $\Delta C$ = C(S, $\tau$; $\sigma_2$) - C(S, $\tau$; $\sigma_1$)")
    ax.axvline(K, color="gray", lw=1.2, label=f"Strike K = {K:g}")
    ax.plot(S[i_peak], dC[i_peak], "o", color=BLACK, ms=9,
            label=f"Peak: ${dC[i_peak]:.2f} at S = {S[i_peak]:.1f}")
    style_axes(ax, -1, 40, "Effect of volatility on the call value", r"$\Delta C$ (dollars)")
    ax.legend(loc="upper left", fontsize=10.5, framealpha=0.95)
    fig2.tight_layout()
    st.pyplot(fig2, clear_figure=True)
    st.markdown(
        "**Findings:** Volatility matters the most where the stock price is near the strike price, "
        "where the probability of finishing in or out of the money is most uncertain. "
        "This is where the payoff's kink is located and where the option's value is most sensitive "
        "to the diffusion caused by volatility."
    )

    # ----- Accuracy check (tables instead of a graph) -----
    st.subheader("Accuracy check against the Black-Scholes formula")

    st.markdown("**Check 1: heat-equation solution versus the formula** (call values in dollars)")
    S_pts = K * np.array([0.8, 0.9, 1.0, 1.1, 1.2])
    h1 = heat_kernel_call(S_pts, K, tau, r, sig1, n=int(n_pts))
    h2 = heat_kernel_call(S_pts, K, tau, r, sig2, n=int(n_pts))
    f1 = bs_call(S_pts, K, tau, r, sig1)
    f2 = bs_call(S_pts, K, tau, r, sig2)
    rows = ["| Price S | Solution, σ₁ | Formula, σ₁ | Error, σ₁ | Solution, σ₂ | Formula, σ₂ | Error, σ₂ |",
            "|---|---|---|---|---|---|---|"]
    for k_, sp in enumerate(S_pts):
        rows.append(f"| {sp:.0f} | {h1[k_]:.4f} | {f1[k_]:.4f} | {abs(h1[k_] - f1[k_]):.1e} "
                    f"| {h2[k_]:.4f} | {f2[k_]:.4f} | {abs(h2[k_] - f2[k_]):.1e} |")
    st.markdown("\n".join(rows))

    st.markdown("**Check 2: shrinking τ toward 0 recovers the payoff** (largest gap between the solution and max(S − K, 0), prices 0 to 200)")
    S_chk = np.linspace(1.0, X_MAX, 200)
    pay = np.maximum(S_chk - K, 0.0)
    rows = ["| Time remaining τ | Largest gap, σ₁ | Largest gap, σ₂ |", "|---|---|---|"]
    for t_ in (1.0, 0.25, 0.05, 0.01, 0.001, 0.0001):
        g1 = float(np.max(np.abs(heat_kernel_call(S_chk, K, t_, r, sig1, n=int(n_pts)) - pay)))
        g2 = float(np.max(np.abs(heat_kernel_call(S_chk, K, t_, r, sig2, n=int(n_pts)) - pay)))
        rows.append(f"| {t_:g} | {g1:.4f} | {g2:.4f} |")
    st.markdown("\n".join(rows))

    st.markdown(
        "**Findings:** The heat-equation solution agrees with the Black-Scholes formula to within "
        f"{max_err:.1e} dollars for prices between 0.5K and 1.5K. "
        "As the time remaining τ shrinks toward 0, the solution approaches the payoff "
        "$\\max(S-K,0)$ (the gap keeps shrinking), so the initial condition of the PDE is recovered."
    )

    # ------------------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------------------
    st.header("Summary of Findings / Conclusion")
    st.markdown(
        "**Question:** How does volatility change a European call's value, especially near the strike price?"
    )
    st.markdown(
        "- The payoff has its kink at $S=K$, so volatility matters most near the strike. "
        "When $S$ is far from the strike, the payoff is a straight line and volatility has little to no effect.\n"
        "- As volatility increases, the call option's value increases.\n"
        "- The Black-Scholes PDE shows why this happens. By transforming the equation into the standard "
        "heat equation, we revealed that volatility acts as the diffusion coefficient:"
    )
    st.latex(r"u_\tau = D\,u_{yy},\qquad D=\frac{\sigma^2}{2}")
    st.markdown(
        "- As volatility increases, so does the rate of diffusion. Doubling volatility from 20% to 40% "
        "quadruples the diffusion coefficient ($D$ goes from $0.02$ to $0.08$), which significantly "
        "lifts the option-value curve near the strike.\n"
        "- After running an accuracy check, letting the time remaining shrink to zero ($\\tau\\to0$) recovers the "
        "sharp terminal payoff $C=\\max(S-K,0)$, which confirms that the initial and boundary conditions "
        "of the PDE were satisfied."
    )

    st.header("Limitations")
    st.markdown(
        "- The Black-Scholes formula assumes volatility is constant, which does not reflect real-world "
        "financial markets. Real asset prices can also experience sudden jumps."
    )

    st.header("References")
    st.markdown(
        "[1] Buchanan, J. R. *Solving the Black-Scholes Equation: An Undergraduate Introduction to "
        "Financial Mathematics* (lecture slides), 2014. Slide 2: initial and boundary conditions for the European call.\n\n"
        "[2] Kohn, R. V. *PDE for Finance Notes*, Spring 2014, Section 2, pp. 1-2. Courant Institute, "
        "New York University (MATH-GA 2706). Reduction of Black-Scholes to the heat equation.\n\n"
        "[3] Goodman, V. and Stampfli, J. *The Mathematics of Finance: Modeling and Hedging*. "
        "Pure and Applied Undergraduate Texts, vol. 7. American Mathematical Society (originally Brooks/Cole, 2001). "
        "Eq. (6.10) and boundary conditions, p. 113; Black-Scholes formula, Eq. (5.10), p. 91.\n\n"
        "[4] *MAT 3880 Final Project: Partial Differential Equations in Financial Markets*. City Tech, Fall 2026. "
        "Problem setup and the recommended transformation route.\n\n"
        "[5] Davis, J. M. *Introduction to Applied Partial Differential Equations*. W. H. Freeman and Company, New York, 2013. "
        "Section 7.4, Example 7.4.4, Eq. (7.27): solution of the heat equation on the whole line (heat kernel)."
    )
