"""English report text and display definitions; evaluated values come from frozen artifacts."""

def write_report(d):
    p,s,e,b,t,f=d.page,d.sub,d.eq,d.text,d.table,d.figure
    sm=d.small; A=d.ATLAS
    pc,n,ci=d.percent,d.number,d.ci
    meta=d.js('data/processed_v1/metadata.json')
    d.file('data/professor/audit/教授数据核查报告.txt')
    d.file('STA4020_Final_Project_Guideline_Fall2026.pdf');d.file('参考思路1.pdf')
    d.js('data/csi800_completion/catalog.json');d.js('config/preprocessing_v1.json')
    d.js('config/return_v1.json');d.js('config/risk_v1.json');d.js('config/portfolio_v1.json')

    p(1,'Data and design','Forecasting and Managing Risk in the CSI 800',True)
    b('The strategy operates on the historical union of CSI 300 and CSI 500 constituents. The aligned panel covers <b>'+f'{len(meta["calendar"]):,}'+' exchange sessions</b> from 6 October 2008 to 6 November 2026 and includes <b>'+f'{len(meta["symbols"]):,}'+' distinct securities</b> across the full period.')
    t(['Source','Available material and role in this study'],[
      ('Instructor package [1]','17 original files covering adjusted prices, monthly returns and capitalization, daily trading activity, a monthly CSI 500 mask, industry and trading lists, factors and a risk-free series.'),
      ('Group RQData supplement [2]','Daily historical membership, calendar, raw OHLC, volume/amount, adjustment factors, price limits, ST/suspension flags, security life cycles, dated industries and corporate actions. Added financial versions, benchmarks and a cash-rate proxy.'),
      ('Integrated model panel','Raw reference closes and dated adjustment factors define one consistent adjusted price basis. Labeled OHL reconstructions reuse validated ratios where available. The professor-linked capitalization series is supplemented by RQData.')],[1.25,4.0],title='Provenance of the input data.')
    b('The original monthly factor packages (218 files each), static industry map and instructor risk-free file were audited, but are not substituted for the dated inputs in the final daily model. Return predictors require neither order-book data nor accounting statements. Dated company information is reserved for risk. The cash proxy uses the previous trading close’s available three-month government yield, converted over elapsed calendar days.')
    f(d.FIGURES+'/01_workflow.png','Prices and trading activity support return forecasts. Market data and company disclosures inform risk. The allocator uses both estimates to form orders.',180)

    p(1,'Data and design','Cleaning and eligibility')
    t(['Input','Cleaning rule'],[
      ('Quotes and returns','Use positive, finite quotes and dated adjustment factors. Use raw quotes and limits for fill checks. Keep genuine extremes and record suspension resumption gaps separately from one-session returns.'),
      ('Feature coverage','Require 252 aligned sessions, 80% genuine quotes and 80% feature coverage at the origin and across its input. Rolling moments generally require 80% valid observations. Zero-fill standardized missing cells with a mask. Clip return inputs at ±8 and risk covariates at ±4.'),
      ('Dated company data','Use the information available at the decision. Keep an unknown industry category and apply age limits of 550 days for financial statements and 93 days for capitalization.'),
      ('Marks and labels','Flag last-quote marks used for NAV while listed. S3 labels require genuine entry and exit quotes. Inference eligibility uses observations through the decision date.')],[1.23,4.0],title='Cleaning and missing-data rules.')
    f(A+'/figures/03_universe_coverage.png','Historical membership, observed data and forecast eligibility are separately counted. Source: aligned market panel.',148)

    p(2,'Return model','')
    b('<b>Can deep learning capture incremental predictive information beyond a conventional linear model?</b> We compare 21-session return forecasts with ridge models built from the same stock histories, missing-data masks and financial priors. We measure the additional signal through the correlation of the deep forecast residual with realized returns after removing its linear association with each ridge forecast.')
    s('Forecast target and trading clock')
    b('At close <i>t</i>, the model observes the previous 126 sessions. Feasible orders execute at close <i>t</i> + 1. The arithmetic return target covers the next 21 close-to-close intervals and ends at close <i>t</i> + 22.')
    e(r'X_{i,t}&=(x_{i,t-125},\ldots,x_{i,t}),',
      r'Y_{i,t}&=\dfrac{C^{\mathrm{adj}}_{i,t+22}}{C^{\mathrm{adj}}_{i,t+1}}-1.')
    s('Forty predictors from prices and trading activity')
    t(['Coordinates','Predictors in model order'],[
      ('1–6','One-day log return; 5-, 10-, 21-, 63-, and 126-session log momentum.'),
      ('7–11','5-, 21-, 63-, and 126-session volatility; 21-session downside volatility.'),
      ('12–17','5-, 21-, and 63-session moving-average deviations; intraday log return; log high/low range; 21-session mean absolute overnight gap.'),
      ('18–22','Volume and amount relative to their 21-session means; 5-to-21 volume mean ratio; 21-session log-volume dispersion; 21-session Amihud illiquidity.'),
      ('23–28','21- and 63-session drawdowns; 21-session momentum relative to CSI 800 total return; 63-session market beta and correlation; close location in the daily range.'),
      ('29–35','CSI 800 total-return index: one-day log return; 5-, 21-, and 63-session momentum; 5-, 21-, and 63-session volatility.'),
      ('36–40','Cross-sectional daily return dispersion; positive-return breadth; mean stock 21-session volatility; mean pairwise 63-session correlation; pool amount relative to its 21-session mean.')],[1.00,4.0],title='The 40 daily coordinates (28 stock-specific, 12 shared market coordinates).')
    s('Feature construction and scale')
    b('Momentum is a log endpoint ratio. Volatility is the sample standard deviation of genuine one-day log returns; downside volatility is the root mean squared negative part. The moving-average deviation and relative trading measures are ratios minus one. Amihud averages absolute arithmetic return divided by traded amount. Beta and correlation use matched stock/index days; pool correlation uses complete common 63-session windows among current quoted members.')
    e(r'\widetilde x_{i,s,j}&=\mathrm{clip}\!\left(\dfrac{x_{i,s,j}-m_j}{s_j},-8,8\right),',
      r'M_{i,s,j}&=\mathbb{I}\{x_{i,s,j}\ \mathrm{missing}\}.')
    b('S1 fits feature moments on its eligible origin rows. The deep stage fits its input moments on the union of unique context rows in its eligible S2 training histories. Masked or missing standardized values enter at zero with a separate missing embedding. The feature set encodes a prior belief that persistence, reversals, liquidity and co-movement may depend on the path and the market regime.')

    p(2,'Return model','S1. Financial prior')
    b('For each horizon <i>h</i> in {5, 21}, construct four realized descriptors over the interval from the entry close <i>t</i> + 1 to the endpoint <i>t</i> + <i>h</i> + 1. Let <i>q</i> be log adjusted price and let <i>m</i> denote the log of one plus the daily equal-weight return of observed members.')
    e(r'R_h&=q_{t+h+1}-q_{t+1},',
      r'V_h&=\mathrm{sd}\!\left(q_j-q_{j-1}: j=t+2,\ldots,t+h+1\right).')
    e(r'M_h&=\max_{t+1\leq a\leq b\leq t+h+1}(q_a-q_b),',
      r'E_h&=R_h-\sum_{j=t+2}^{t+h+1} m_j.')
    b('The eight-vector <i>v</i> concatenates (R, V, M, E) for both horizons. Risk descriptors use a genuine path for volatility and drawdown. The market-relative prior uses the dynamic equal-weight stock pool; this is distinct from the CSI 800 total-return index used for benchmark features.')
    e(r'\mathcal{L}_{1,y}(B,b)&=\sum_{(i,t)\in\mathcal{T}^{(1)}_y}\left\Vert v_{i,t}-B^\top\widetilde{x}_{i,t}-b\right\Vert_2^2+20\,\Vert B\Vert_F^2,',
      r'(\widehat B_y,\widehat b_y)&=\argmin_{B,b}\;\mathcal{L}_{1,y}(B,b).')
    b('A single ridge fit supplies eight linear forecasts from the 40 origin features, with an unpenalized intercept. Each historical training observation uses the prior from its own annual block. Residual scales measure historical in-fit dispersion.')
    e(r'P_{i,t}=\left[\mathrm{clip}\!\left(\dfrac{\widehat v_{i,t}-m_v}{s_v},-8,8\right),\quad \log\max\!\left(\dfrac{\widehat\sigma_{v,y(t)}}{s_v},10^{-4}\right)\right].')
    b('The two eight-vectors are expressed in the target coordinates estimated from the outer S2 training pool. <i>m</i><sub>v</sub> and <i>s</i><sub>v</sub> are training moments with a scale floor. Historical raw priors and residual scales stay fixed when the outer coordinate system changes. The 16 coordinates are available without the realized forward return or forward volatility of the predicted stock.')
    sm('<b>Economic role.</b> The prior summarizes ordinary linear price, volume and market relationships. It keeps those summaries separate from the incremental representation, without assuming they form a complete expected-return model or represent an asset-pricing equilibrium.')

    p(2,'Return model','S2. Prior anchor and latent revision')
    b('The student encoder sees the 126 rows ending at the decision. A teacher encodes the 21 realized feature rows from <i>t</i> + 2 to <i>t</i> + 22, <b>only during historical training</b>. Each encoder uses an input projection plus a missingness projection, position embeddings, a summary token, four 128-wide Transformer blocks, eight attention heads and 512-wide feed-forward layers.')
    e(r'Q=UW_Q,\qquad K=UW_K,\qquad V=UW_V,',
      r'\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\!\left(\dfrac{QK^\top}{\sqrt{d_k}}\right)V.')
    b('Here <i>U</i> is the layer-normalized token sequence for a head. Heads are concatenated and projected; residual connections and a GELU feed-forward layer complete each block. Attention is within a historical input sequence. The student masks contiguous segments until at least 30% of time rows are masked and independently drops feature groups with probability 0.25. The teacher is not augmented.')
    e(r'z=\mathrm{sg}[T_{\bar\theta}(X^+)],\qquad a=\mathrm{sg}[A_{\bar\phi}(P)],\qquad d=z-a,',
      r'h=T_\theta(X),\qquad u=F_\psi([h,a]).')
    e(r'\mathcal{L}_{A}&=\left\Vert A_\phi(P)-z\right\Vert_2^2,',
      r'\mathcal{L}_{R}&=\left\Vert u-\mathrm{clip}\!\left(\dfrac{d-m_d}{s_d},-8,8\right)\right\Vert_2^2.')
    b('The stop-gradient operator <i>sg</i> prevents the revision objective from moving the teacher or the stable anchor. The online anchor learns to predict the teacher from the financial prior alone. The revision branch learns the standardized displacement conditional on the history and anchor. Separate AdamW parameter groups update the anchor and the encoder/revision branch. The running displacement moments are learned only from training batches.')
    e(r'\bar\theta\leftarrow 0.996\bar\theta+0.004\theta,\qquad \bar\phi\leftarrow 0.99\bar\phi+0.01\phi,',
      r'\widehat\Delta=m_d+s_d\odot u.')
    b('The ideal squared-error argument is a conditional projection: with a fixed future representation, the optimal revision is the difference between its conditional means with and without history. The squared norm of that difference is the theoretical MSE gain in latent space. It does not guarantee a finite-sample gain in return IC or after-cost performance.')
    sm('This is an annual project implementation of the prior-anchored idea [3], not a replication of the paper’s inputs, splits, portfolio rules or reported results.')

    p(2,'Return model','S3. Arithmetic return readout')
    b('The S2 representation is frozen before S3. A 312-coordinate descriptor combines a direct summary of the input, the financial prior, the stable anchor and the unstandardized revision. The prediction path never queries the teacher, outcome values or future masks.')
    e(r'D_{i,t}=[\ \overline{\widetilde X}_{i,t}^{\,(40)},\ P_{i,t}^{(16)},\ a_{i,t}^{(128)},\ \widehat\Delta_{i,t}^{(128)}\ ].')
    e(r'g_\omega(D)=w_2^\top\mathrm{Dropout}(\mathrm{GELU}(W_1\mathrm{LN}(D)+b_1))+b_2.')
    e(r'\widehat Y_{i,t}&=m_Y+s_Yg_\omega(D_{i,t}),',
      r'\mathcal{L}_3&=\dfrac{1}{|\mathcal{D}|}\sum_{t\in\mathcal{D}}\dfrac{1}{N_t}\sum_{i=1}^{N_t}\left(g_\omega(D_{i,t})-\dfrac{Y_{i,t}-m_Y}{s_Y}\right)^2.')
    b('The hidden width is 256 and dropout is 5% in training. Mean and standard deviation of the arithmetic label come from that year’s eligible S3 training rows. Dates have equal weight in the loss. Development selects one S2 epoch and two S3 epochs, each capped at 1,000 optimizer updates. An epoch samples the training history within this update budget.')
    t(['Control','Model and purpose'],[
      ('Historical mean','Mean matured 21-session arithmetic return by stock; pooled training mean when fewer than 25 labels are available. Required forecast reference.'),
      ('Current-day ridge','Ridge on the 40 standardized origin features with the same annual clock and arithmetic target. A simple linear comparator.'),
      ('History ridge','Linear readout of all 126 × 40 values, their missing masks and the same 16 priors. Two development-only choices of regularization are compared in Section 5.')],[1.4,3.8],title='Return forecast controls.')
    b('Training uses AdamW with learning rate 0.0001, S2 batch size 256 and a fixed annual seed rule. S3 batches are daily cross-sections. No checkpoint is chosen using that forecast year’s outcomes. A nonlinear readout can exploit interactions in time and across inputs; estimating those interactions from noisy returns is also a source of instability.')

    p(2,'Return model','Sample periods and annual fit boundaries')
    t(['Calendar block','Role in the study'],[
      ('Oct. 2008–2009','Price and feature warm-up. Rolling predictors use lookbacks of up to 126 sessions.'),
      ('2010–2011','Initial ridge history. The first past-only S1 prior block is 2012.'),
      ('2012–2017','Initial deep training history. The first annual forecast block is 2018.'),
      ('2018–2019','Development forecasts, checkpoint selection, risk and allocation configuration, and signal calibration.'),
      ('2020–2025','Six-year primary test. Return parameters refit annually on expanding history. Risk parameters refit quarterly on a rolling window.'),
      ('2026 to 6 Nov.','Confirmation on the continuing test account. Evaluation uses completed labels.')],[1.22,3.75],title='Sample periods and their roles.')
    b('The fit for year <i>y</i> uses training labels ending strictly before 1 January <i>y</i>. Each historical S1 prior comes from its own past-only fit. S2 normalization, teacher targets and S3 target moments use the outer training history. At the 2020 boundary, the last eligible 2019 origin is 29 November with a 31 December label endpoint.')
    sm('The development ledger and the primary test use separate accounts. The test account starts in January 2020 and continues through 2026. The later comparisons use chronologically valid forecasts but were proposed after earlier test results had been seen.')

    p(3,'Risk model','Daily conditional variance with company information')
    b('Volatility clusters, and stocks within an industry need not have the same risk level. GARCH-X uses a separate zero-mean daily log-return model with a time-varying variance target. It does not subtract or read the 21-session return forecast. Let <i>g</i> be the industry and let <i>z</i> contain company information available at close <i>s</i> − 1.')
    b('Risk coefficients use the previous 1,260 sessions and 252 sessions for state warm-up. Company variables and industry are lagged for the daily variance outcome. A disclosure enters no earlier than the next exchange session.')
    e(r'r_{i,s}&=\sqrt{h_{i,s}}\,\varepsilon_{i,s},',
      r'\tau_{i,s}&=\exp\!\left\{\mathrm{clip}(a_g+\theta^\top z_{i,s-1},-12,12)\right\}.')
    e(r'h_{i,s}=(1-\alpha_g-\beta_g)\tau_{i,s}+\alpha_g r_{i,s-1}^2+\beta_g h_{i,s-1},\qquad \alpha_g+\beta_g<0.995.')
    b('The six inputs are log market capitalization, debt/assets, trailing ROE, trailing operating cash flow/average assets, year-over-year asset growth, and the standard deviation of quarterly ROA over up to eight quarters (minimum six). Within-industry standardization and missingness flags give 12 inputs; a leverage-by-financial-sector interaction adds one. Missing values use the industry center, with missingness retained as information.')
    e(r'\min_{a,\alpha,\beta,\theta}\;\dfrac{1}{2|\mathcal{D}|}\sum_{s\in\mathcal{D}}\dfrac{1}{N_s}\sum_{i=1}^{N_s}\left[\log h_{i,s}+\dfrac{r_{i,s}^2}{h_{i,s}}\right]+\mathcal{P}(a,\alpha,\beta,\theta).')
    b('Gaussian QMLE is a working loss; it does not require Gaussian simulation innovations. The fit uses returns in percentage units, then converts conditional variances to decimal-return units for risk. Industry intercepts and dynamics are shrunk; the company L2 penalty is 0.01, chosen in development. If the lagged return is missing, replace its squared shock by the previous conditional variance. Refilter on quarterly parameter changes.')
    s('Risk variants')
    b('Ordinary GARCH drops company covariates [4]. The GJR variants add a negative-shock term [5]. With an industry estimate <i>κ</i><sub>g</sub> of the negative share of innovation second moments, the asymmetric contribution is normalized so expected persistence is governed by <i>p</i><sub>g</sub>. The three nonnegative mixture weights sum to one.')
    e(r'h_{i,s}&=(1-p_g)\tau_{i,s}+p_g\left[a_g^*r_{i,s-1}^2 + b_g^*h_{i,s-1}\right.',
      r'&\qquad\left.{}+\dfrac{c_g^*r_{i,s-1}^2}{\kappa_g}\,\mathbb{I}\{r_{i,s-1}<0\}\right].')
    sm('The variance target describes the current conditional state, not an unconditional variance under changing covariates. Company information may help distinguish stocks with similar past volatility, but stale statements, industry shifts and a noisy daily variance proxy can weaken that gain.')

    p(3,'Risk model','Joint risk, tail losses and stress tests')
    b('<b>Standalone risk study.</b> Estimate pairwise Kendall tau-b on the trailing 252 innovation dates with at least 60 overlapping observations. Transform to elliptical latent correlations; shrink by 0.75 toward a constant correlation target, repair positive semidefiniteness, then use a Student copula with 30 degrees of freedom [6]. Both dependence parameters were selected in development.')
    e(r'R^0_{ij}=\sin\!\left(\dfrac{\pi\widehat\tau_{ij}}{2}\right),\qquad R=\mathrm{CorrPSD}(0.25R^0+0.75R^{\mathrm{cc}}),',
      r'Z\sim t_{30}(0,R),\qquad U_i=T_{30}(Z_i).')
    b('Map the uniforms through finite empirical innovation quantiles from 756 sessions. An industry pool substitutes for fewer than 126 valid stock innovations. Recenter and scale the simulated margins. Across 10,000 simulated paths, the first shock updates variance during the entry bridge; only the next 21 shocks enter holding returns. Future company states are frozen within each path.')
    e(r'R_i^{(b)}=\exp\!\left(\sum_{j=2}^{22}r_{i,t+j}^{(b)}\right)-1,',
      r'\Sigma=\mathrm{Cov}_b(R^{(b)}),\qquad L_b(w)=-w^\top(R^{(b)}-\overline{R}).')
    e(r'\mathrm{VaR}_q(L)&=F_L^{-1}(q),',
      r'\mathrm{ES}_q(L)&=\min_v\left[v+\dfrac{\mathbb{E}[(L-v)_+]}{1-q}\right].')
    b('Portfolio covariance comes from arithmetic scenario returns, not from the latent copula matrix. VaR and ES are reported for total loss and for unexpected loss centered on the risk distribution’s own mean. Tail budgets use the centered loss and are not forced to match the return forecast [7].')
    s('Extreme-value and market stresses')
    b('Fit a generalized Pareto model [12] to pooled industry standardized losses above the trailing 1,260-session 95th percentile, checking the 90th and 97.5th percentiles and requiring 100 exceedances. For threshold <i>u</i>, exceedance <i>x</i>, scale <i>β</i> and shape <i>ξ</i>, the fitted conditional CDF is')
    e(r'G(x\mid L>u)=1-(1+\xi x/\beta)^{-1/\xi},\quad x\geq0,\quad 1+\xi x/\beta>0.')
    b('ES is not finite when shape is at least one. The fitted tail informs finite stress scenarios, rather than an unbounded arithmetic-return simulator. Other stresses apply market shocks of −5%, −10% and −20%, replay known historical shocks, or apply a hypothetical 2% extra discount to illiquid stocks. These are severity scenarios, not event probabilities.')
    sm('Standalone outputs include independent equal-weight reference VaR/ES, risk bands and an equity-budget overlay. These outputs are diagnostic; the actual portfolio uses the separate construction in Section 4.')

    p(4,'Portfolio construction','From forecasts and risk states to target weights')
    b('<b>Executed strategy risk engine.</b> To compare variance models under a common innovation law, use the previous 756 dates of ordinary-GARCH innovations, with historical industry-day medians for missing entries (market-day fallback). Demean and scale each margin; keep the 736 contiguous 21-session cross-sectional blocks. This preserves same-day dependence and within-block order.')
    e(r'H_{i,1}=h_{i,t+1\mid t},\qquad H_{i,k+1}=(1-p_i)\tau_{i,t}+p_i H_{i,k},',
      r'p_i=\alpha_g+\beta_g\quad\mathrm{or}\quad p_i=p_g.')
    e(r'R_i^{(b)}&=\exp\!\left(\sum_{k=1}^{21}\sqrt{H_{i,k+1}}\,u_{i,b+k-1}\right)-1,',
      r'\Sigma_t&=0.85S_R+0.15D_R C_\rho D_R+10^{-10}I.')
    b('Here <i>H</i><sub>1</sub> is the entry-bridge variance. The path evolves by conditional expectations; it does not simulate a new variance shock at each step. <i>S</i><sub>R</sub> and <i>D</i><sub>R</sub> are scenario covariance and standard deviations. <i>C</i><sub>ρ</sub> is constant correlation with the mean recent eligible-stock innovation correlation, clipped to [0, 0.95] using 252 dates. Center scenario losses around their own means.')
    s('Calibrate the return signal, then solve a convex allocation')
    e(r'\widehat b&=\max\!\left(0,\dfrac{\sum_{t\in\mathcal{D}_{\mathrm{dev}}}\mathrm{Cov}_i(\widehat Y_{i,t},Y_{i,t})}{\sum_{t\in\mathcal{D}_{\mathrm{dev}}}\mathrm{Var}_i(\widehat Y_{i,t})}\right),',
      r'\mu_{i,t}&=\widehat b\,\mathrm{clip}(\widehat Y_{i,t}-\overline{\widehat Y}_t,\,-5s_t,\,5s_t).')
    e(r'\max_w\ \mu_t^\top w-\frac{\lambda}{2}w^\top\Sigma_t w-0.001\Vert w-w^-\Vert_1-10\eta.')
    e(r'\sum_i w_i=1,\qquad 0\leq\ell\leq w\leq u,',
      r'Gw\leq\max(Gw^{\mathrm{EW}}+0.10,G\ell),\qquad \eta\geq0.')
    e(r'\mathrm{ES}_{.95}[-w^\top(R-\overline{R})]\leq1.25\,\mathrm{ES}^{\mathrm{GARCH}}_{.95}(w^{\mathrm{EW}})+\eta.')
    b('Calibration uses complete 2018–2019 labels and within-date centered returns; the main slope is 0.2778. The clipping scale is the eligible cross-sectional standard deviation. The common risk aversion is 2, chosen from {2, 10, 50} by average development Sharpe across the four variance variants.')
    b('The turnover penalty is relative to current weights at the decision close. The industry membership matrix <i>G</i> maps stock weights to sector weights. A frozen holding has equal lower and upper bounds at its current weight. An ineligible non-frozen position cannot increase. New eligible positions are capped at 3%, with industry exposure capped at equal weight plus ten percentage points, subject to frozen exposure.')
    sm('The candidate set starts with the top 150 signals, held names, and up to five top eligible names per industry. The solver expands the set if needed. Auxiliary variables linearize turnover; exact scenario-ES subgradient cuts enforce the tail budget. Slack is available only as a last-resort feasibility device and recorded. Main primary-test targets used zero ES slack.')

    p(4,'Portfolio construction','Dynamic decisions and the execution ledger')
    b('The primary test opens a fresh account on 2 January 2020. Scheduled decisions occur every 21 exchange sessions. A daily risk monitor can trigger a new decision between scheduled dates after a five-session cooldown. The monitor uses actual weights and the most recent scenario correlation, with the latest GARCH variance state.')
    e(r'V_t(w)=\rho\left(\sum_i w_i\sqrt{h_{i,t+1}}\right)^2+(1-\rho)\sum_i w_i^2h_{i,t+1}.')
    t(['Decision reason','Trigger or action'],[
      ('Scheduled','Apply the fixed 21-session decision calendar. Annual return-model updates alone do not force a rebalance.'),
      ('Risk','When portfolio/reference forecast volatility exceeds 1.35, the risk-trigger rule uses twice the usual risk aversion.'),
      ('Cash','Reinvest if cash exceeds 3% of NAV, subject to eligible names and execution constraints.'),
      ('Concentration','Consider rebalancing if a drifted holding exceeds 4.5%, or 1.5 times the ordinary position cap.')],[1.1,4.0],title='The same decision rules apply across signal comparisons.')
    b('At the next close, update corporate-action rights and marks, sell when allowed, then buy within available cash. Check observed status, suspension and direction-specific price limits at execution. An unfilled order is canceled; a persistent known exit is retried. The target is fully invested, while actual weights may temporarily include cash, blocked holdings, stale marks or pending conversion rights.')
    e(r'V_t^{\mathrm{NAV}}&=B_t+\sum_i n_{i,t}P^{\mathrm{mark}}_{i,t}+E_t^{\mathrm{rights}},',
      r'R_t^{\mathrm{net}}&=\dfrac{V_t^{\mathrm{NAV}}}{V_{t-1}^{\mathrm{NAV}}}-1.')
    b('Fees are 10 basis points on executed buys plus sells. Positions are fractional adjusted total-return units, with no second credit for dividends. Share conversion uses event-specific instructions and no fictitious quote for unlisted successors. Unquoted rights carried at predecessor value are flagged; zero-value sensitivity is saved. An unresolved terminal holding is not silently removed.')
    b('The executed <b>1/N</b> benchmark uses the same eligible pool, scheduled decisions, execution lag, fill constraints and fees. It divides residual investable weight equally among eligible free names after reserving frozen holdings. It has no alpha optimization or dynamic triggers. The alpha-only ablation removes the variance objective and ES limit and disables the risk trigger. The variance variants replace only the risk process.')
    sm('The return-to-risk interface is deliberately modular: expected return selects attractive names; covariance and tail losses limit concentration and joint downside. Shared market data and optimized weights do not make the two modules statistically independent.')

    write_results(d)


def write_results(d):
    p,s,e,b,t,f=d.page,d.sub,d.eq,d.text,d.table,d.figure
    sm=d.small; A=d.ATLAS; L=d.LINEAR; E=d.ECON; W=d.ROLL
    pc,n,ci=d.percent,d.number,d.ci
    rs=d.js('output/return_v1/evaluation/summary.json')['panels']
    pr=d.js('output/portfolio_v1/evaluation/performance.json')
    lt=d.js(L+'/evaluation/paired_prediction_tests.json')
    lp=d.js(L+'/evaluation/paired_portfolio_tests.json')
    lr=d.js(L+'/evaluation/prediction_summary.json')
    lv=d.rows(L+'/evaluation/portfolio_metrics.csv')
    wr=d.js(W+'/evaluation/prediction_summary.json')
    wt=d.js(W+'/evaluation/paired_portfolio_tests.json')
    wv=d.rows(W+'/evaluation/portfolio_metrics.csv')
    d.js('data/processed_v1/quality_checks.json');d.js('data/processed_v1/splits/annual_manifest.json')
    d.js('output/risk_v1/marginal_complete.json');d.js('output/risk_v1/joint_selection.json');d.js('output/portfolio_v1/locked_selection.json')
    d.js('output/portfolio_v1/evaluation/paired_Sharpe_bootstrap.json');d.js('output/risk_v1/evaluation/VaR_ES_backtests.json')
    case_rows=d.rows(E+'/all_calendar_quarters.csv');d.js(E+'/selected_cases.json');d.js(E+'/ledger_reconciliation.json')
    for q in ['2022Q3','2025Q3','2024Q1']:
        for name in ['reconciliation.json','stock_attribution.csv','industry_attribution.csv','signal_and_holding_timeline.csv']:
            d.file(f'{E}/cases/{q}/{name}')
    d.file(E+'/cases/2024Q1/legacy_holdings_new_model_labels.csv')
    panels=[('Development','development_2018_2019'),('Primary test','primary_OOS_2020_2025'),('2026 confirmation','confirmation_2026')]
    names={'Equal_weight':'1/N','Alpha_only':'Alpha only','GARCH':'GARCH','GARCH_X':'GARCH-X','GJR':'GJR','GJR_X':'GJR-X',
           'STOCK_JEPA':'Deep model','LinearHistory':'History ridge (MSE)','LinearHistoryRank':'History ridge (RankIC)',
           'Linear40':'Current-day ridge','Expanding':'Expanding','Rolling8':'8-year rolling','Rolling5':'5-year rolling'}
    def perf(source,model,period):return next(r for r in source if r['model']==model and r['period']==period)
    def predrow(label,r):return [label,n(r['IC']['mean'],4),n(r['RankIC']['mean'],4),n(r['date_mean_MSE'],6),n(r['date_mean_MAE'],5)]
    def prows(source,models,period):
        return [[names[m],pc(r['total_return'] if period=='confirmation' else r['annualized_return']),pc(r['annualized_volatility']),n(r['Sharpe']),pc(r['maximum_drawdown'])] for m in models for r in [perf(source,m,period)]]
    ph=['Strategy','Net return','Ann. vol.','Sharpe','Max. drawdown']
    pw=[1.67,1,1,0.8,1.16]

    p(5,'Results','Main model output: return forecasts')
    b('A forecast is a stock’s expected 21-session arithmetic return before trading costs. IC is Pearson correlation between forecasts and realized returns <i>across stocks on the same date</i>; RankIC applies the same calculation to ranks. MSE and MAE average cross-sectional errors by date. The portfolio evaluation below uses a different object: daily net P&amp;L of actual simulated holdings.')
    e(r'\mathrm{IC}_t=\mathrm{Corr}_i(\widehat Y_{i,t},Y_{i,t}),\qquad \overline{\mathrm{IC}}=\frac{1}{D}\sum_{t=1}^D\mathrm{IC}_t.')
    t(['Period / forecast','IC','RankIC','MSE','MAE'],[
      predrow(label+' / Deep model',rs[key]['STOCK_JEPA']) for label,key in panels
    ]+[predrow('Primary / historical mean',rs[panels[1][1]]['historical_mean']),predrow('Primary / current-day ridge',rs[panels[1][1]]['linear_Ridge'])],
      [2.35,.75,.86,.95,.85],title='Cross-sectional forecast diagnostics. All losses use decimal arithmetic returns.')
    b('The deep model produces 1,666,265 stock-date forecasts from 2018 to 2026. The primary test has 1,433 matched forecast dates, and confirmation has 181. Adjacent labels share most of the same 21-day interval. Newey-West/HAC inference uses 21 lags, and paired comparison intervals use 63-date blocks.')
    f(d.FIGURES+'/05_rolling_IC_RankIC.png','Trailing IC and RankIC on completed labels. Shading marks development. The dotted line marks the start of the 2026 confirmation period.',270)

    p(5,'Results','Main strategy and the 1/N benchmark')
    b('The main strategy combines the expanding-window deep return model with GARCH-X allocation. All entries use the executed research ledger, after fees. Net annual return compounds daily returns and raises wealth to 252 divided by the number of daily observations. Annualized volatility and excess-return Sharpe use the square root of 252. Drawdown is measured from the running peak, including opening wealth.')
    m=['Equal_weight','Alpha_only','GARCH','GARCH_X','GJR','GJR_X']
    t(ph,prows(pr,m,'primary_OOS'),pw,title='Primary test, 2020–2025. Net return is annualized; 1,454 daily returns.')
    t(ph,prows(pr,m,'confirmation'),pw,title='Confirmation through 6 November 2026. Net return is cumulative; 203 daily returns.')
    stats=benchmark_bootstrap(d)
    b('In 2020–2025 the main model earned 9.45% annualized net versus 7.49% for 1/N, with 2.29 percentage points less annualized volatility and a 1.92-point smaller maximum drawdown. The paired 95% block interval for the Sharpe difference is <b>'+ci(stats['primary_OOS']['sharpe_ci'])+'</b>. In 2026, cumulative return was 15.31% versus −6.21%. These results support economic usefulness in the recorded sample; they do not establish an unconditional edge.')
    b('The alpha-only ablation earned 12.60% annualized in the primary test at 21.31% volatility, versus 9.45% at 17.41% for the main strategy. Risk constraints reduced volatility and drawdown in this comparison but surrendered return and Sharpe. This is the realized cost of tighter risk control, not evidence that every constraint improved risk-adjusted performance.')
    sm('The 1/N intervals are report calculations from the saved daily returns on identical dates: 5,000 paired circular 63-session blocks, with the same lagged cash proxy. Intervals do not adjust for research search.')

    p(5,'Results','Wealth paths, trading and realized risk')
    f(A+'/figures/19_separate_period_wealth.png','Actual strategy wealth shown separately by period. The development account resets at the beginning of the 2020 test. The 2026 panel rebases the continuing test account for display. Source: executed portfolio atlas.',178)
    a=next(x for x in d.js('output/portfolio_v1/evaluation/allocation_diagnostics.json') if x['model']=='GARCH_X')
    b('The main primary-test ledger records 94 decisions: 79 scheduled and 15 dynamic. The dynamic calls were cash or concentration driven, not risk calls. The mean effective holding count was '+n(a['mean_effective_holdings'],1)+' and mean active share versus GARCH was '+pc(a['mean_active_share_vs_GARCH'])+'. The small weight difference helps explain why the four variance variants produced very similar primary-test returns.')
    q=d.js('output/portfolio_v1/evaluation/individual_variance_QLIKE.json')
    t(['Variance model','Primary ΔQLIKE','HAC p','2026 ΔQLIKE','HAC p'],[
      [names[x],n(a['difference'],6),n(a['HAC_pvalue']),n(c['difference'],6),n(c['HAC_pvalue'])] for x in ['GARCH_X','GJR','GJR_X'] for a,c in [(perf(q,x,'primary_OOS'),perf(q,x,'confirmation'))]
    ],[1.2,1.28,.7,1.28,.7],title='Individual one-day variance loss versus ordinary GARCH. Lower is better.')
    e(r'\mathrm{QLIKE}_{i,s}=\log h_{i,s}+\dfrac{r_{i,s}^{2}}{h_{i,s}}.')
    b('GARCH-X had a very small primary-test loss improvement (−0.000400, HAC p = 0.282) and a higher 2026 loss (+0.001157, p = 0.037). The paired primary-test Sharpe interval versus ordinary GARCH is [−0.041, 0.037]. Company conditioning adds economic structure, but the evidence does not show that it reliably beats plain GARCH. GARCH-X was selected by development Sharpe at the common risk aversion.')
    sm('QLIKE uses squared daily log returns as a noisy variance proxy [8]. The VaR and ES tests below use actual strategy positions and standalone equal-weight probes.')

    p(5,'Results','Tail calibration: two distinct forecast objects')
    b('For actual holdings, the one-session risk forecast is formed from post-execution positions at close <i>t</i>. The outcome is next-close marked market loss before the following execution fee. This is the risk of the chosen portfolio at that point, not the volatility of its return signal or an equal-weight basket.')
    ar=d.js('output/portfolio_v1/evaluation/actual_holdings_VaR_ES.json')
    ar=[x for x in ar if x['marks']=='all_marks' and x['VaR_level']==.95]
    t(['Sample / strategy','Breaches','Rate','Kupiec p','Joint cover p','VaR–ES p'],[
      [label+' / '+names[m],str(x['exceedances'])+'/'+str(x['observations']),pc(x['exceedance_rate']),n(x['Kupiec_pvalue'],5),n(x['Christoffersen_CC_pvalue'],4),n(x['joint_VaR_ES_HAC_pvalue'],4)]
      for label,phase in [('Primary','primary_OOS'),('2026','confirmation')] for m in ['Equal_weight','GARCH','GARCH_X'] for x in [perf(ar,m,phase)]
    ],[1.78,1,.79,.88,1.0,.94],title='Actual-holdings one-day 95% VaR and ES tests.')
    b('Kupiec measures unconditional breach frequency [9]; Christoffersen joint coverage adds exception independence [10]. A HAC Wald test evaluates joint VaR–ES identification moments; a joint FZ0 loss is also stored [11]. Primary-test GARCH-X breaches were less frequent than 5% and clustered (joint coverage p = 0.0038). In 2026 the 10/202 breach count is consistent with nominal frequency, with limited tail observations.')
    e(r'\mathbb{E}\left[\mathbb{I}\{L>v\}-(1-q)\right]&=0,',
      r'\mathbb{E}\left[e-v-\dfrac{(L-v)_+}{1-q}\right]&=0.')
    t(['Standalone probe','Primary 95% breaches','2026 95% breaches','Interpretation'],[
      ('One session','62/1,454 (4.26%)','17/202 (8.42%)','Primary joint coverage rejects; 2026 frequency rejects at 5%.'),
      ('21 held sessions','2/68 (2.94%)','1/8 (12.50%)','Few non-overlapping observations; weak power, especially at 99%.')],[1.15,1.3,1.22,2.05],title='Standalone equal-weight risk study, not an executed strategy.')
    b('In the standalone study, three of 103 scenario snapshots were flagged for Monte Carlo sensitivity. Common shocks, discrete prices, suspension and conversion gaps make market-tail calibration difficult. The fresh-mark subset is a sensitivity check conditional on observability, not a replacement for the full marked sample.')
    sm('A favorable loss score, a non-rejected coverage test and a low realized drawdown answer different questions. None is sufficient on its own to validate the entire risk distribution.')

    p(5,'Results','Linear controls with matched return information')
    b('The linear comparison uses the same 126-session history, 40 coordinates, missing indicators, 16 priors, S3 training rows and arithmetic labels. Flattening yields 10,096 inputs. The ridge model is affine; it can assign distinct lag weights but has no learned interactions. Both variants minimize date-weighted squared loss; only their development selection criterion differs.')
    e(r'z_{i,t}=[\mathrm{vec}(\widetilde X_{i,t}),\mathrm{vec}(M_{i,t}),P_{i,t}],\qquad \widehat Y^{\mathrm{lin}}_{i,t}=a+b^\top z_{i,t}.')
    e(r'\min_{a,b}\;\dfrac{1}{D}\sum_{t=1}^{D}\dfrac{1}{N_t}\sum_{i=1}^{N_t}\left(Y_{i,t}-a-b^\top z_{i,t}\right)^2+\lambda\Vert b\Vert_2^2.')
    b('Development MSE selected the strongest tested penalty (100,000); development RankIC selected 0.01 on the same fitted ridge family. Thus the second comparator is not a direct rank-loss fit. The optimizer and risk engine are fixed for portfolio substitution; each signal uses its own calibration slope from the same development-only rule.')
    for label,key in panels[1:]:
        t(['Forecast','IC','RankIC','MSE','MAE'],[predrow(names[m],lr[key][m]) for m in ['STOCK_JEPA','LinearHistory','LinearHistoryRank','Linear40']],
          [2.15,.8,.9,.96,.9],title=label+' prediction results on common labels.')
    b('The deep signal leads both history controls on mean IC and RankIC in the primary test, while the MSE-selected ridge has lower raw MSE. This is consistent with shrinkage improving level accuracy without maximizing the ability to rank stocks. Primary-test paired IC and RankIC differences relative to the history controls are not individually decisive at the 95% block level.')

    p(5,'Results','What does the deep signal add?')
    b('To separate shared ranking information from an additional component, standardize both signals within the known cross-section at close <i>t</i>. Regress the standardized deep signal on the standardized linear signal without outcomes. With <i>ρ</i><sub>t</sub> their correlation, the residual is')
    e(r'u_{i,t}=z^{\mathrm{deep}}_{i,t}-\rho_t z^{\mathrm{lin}}_{i,t},\qquad \mathrm{IncIC}_t=\mathrm{Corr}_i(u_{i,t},Y_{i,t}).')
    b('Projection uses the known candidate set, including rows whose labels are later missing. Realized returns are used only to score the residual on matched complete labels. Incremental IC is distinct from the model’s internal latent revision and from the raw IC difference between two predictors.')
    key=panels[1][1]
    t(['Linear component removed','Mean incremental IC','Paired 95% interval'],[
        [names[m],n(x['mean'],5),ci(x['paired_circular_block63_CI95'],5)] for m in ['LinearHistory','LinearHistoryRank'] for x in [lt[key][m]['incremental_IC']]
    ],[2.3,1.27,1.8],title='Primary-test incremental IC, conditional on each linear control.')
    f(L+'/figures/05_incremental_prediction.png','Paired 63-date block intervals for residual forecast IC, by period and control. The projection does not fit on realized returns. Source: matched-history experiment.',194)
    b('The positive residual association supports additional return information beyond these fitted linear controls. It does not identify a specific nonlinear economic mechanism. Regularization, missingness treatment and finite-sample estimation can also change the linear comparison. An investable strategy based only on the orthogonalized component was not executed.')

    p(5,'Results','Signal substitution under fixed GARCH-X')
    models=['STOCK_JEPA','LinearHistory','LinearHistoryRank']
    t(ph,prows(lv,models,'primary_OOS'),pw,title='Primary test, 2020–2025. Net return is annualized.')
    t(ph,prows(lv,models,'confirmation'),pw,title='2026 confirmation. Net return is cumulative.')
    f(d.FIGURES+'/07_separate_period_portfolio.png','Executed net wealth under common GARCH-X risk controls. Each period is shown relative to its opening value. The test account starts in 2020 and continues into 2026.',181)
    b('The deep signal raised primary-test annual return by 0.57 percentage points relative to the MSE-selected ridge, while the ridge had lower volatility, lower drawdown and higher Sharpe. The deep strategy exceeded the RankIC-selected ridge on all four reported primary portfolio metrics. Against the MSE and RankIC controls, the paired primary Sharpe intervals are '+ci(lp['primary_OOS']['LinearHistory']['Sharpe_difference_CI95'])+' and '+ci(lp['primary_OOS']['LinearHistoryRank']['Sharpe_difference_CI95'])+'. Both include zero.')
    b('Trading partly explains the difference. The MSE-selected ridge had 2.43 times annual gross turnover against 10.87 for the deep signal; the RankIC-selected ridge had 19.28. Gross turnover here is executed buy plus sell notional over prior NAV, annualized. 2026 favors the deep signal in this comparison, but covers only 203 daily observations and continues the earlier holdings.')

    p(5,'Results','Economic attribution from the trade records')
    b('Quarterly differences are decomposed from executed positions. For each asset, P&amp;L is end value minus start value, minus buys, plus sells, minus internal conversion transfers. Cash interest, fees and the small reporting-threshold residual are separate. Each strategy’s P&amp;L is divided by its own opening NAV before subtraction. The decomposition reconciles active return; it does not isolate risk-adjusted alpha.')
    t(['Primary-test case','Market proxy','Deep','MSE ridge','RankIC ridge'],[
      [q[:4]+' '+q[4:],*[pc(x[k]) for k in ['market_return','STOCK_JEPA_return','LinearHistory_return','LinearHistoryRank_return']]] for q in ['2022Q3','2025Q3','2024Q1'] for x in [next(y for y in case_rows if y['quarter']==q)]
    ],[1.5,1,1,1.08,1.19],title='Retrospective cases: one defensive, one rising-market, and one counterexample.')
    s('2022 Q3: selective relative strength in a falling market')
    b('The deep strategy lost less than both controls. Broad 63-session winners lagged losers by 4.44 points, while low volatility led high volatility by 7.66 points. On 11 July, stock 603379 had +13.19% trailing 63-session momentum and +28.91% relative amount. Its deep rank was at the 99.37th percentile, versus 30.71 and 64.34 for the controls. The deep portfolio bought about 3% on 12 July; that stock contributed about +0.91 points relative to both controls.')
    sm('<b>Reasonable interpretation.</b> Selective price/volume persistence is consistent with the records, even though generic momentum did not lead. This case does not prove that the model learned a hedge.')
    s('2025 Q3: participation in a stronger, higher-volatility market')
    b('Winners led losers by 27.44 points; low volatility lagged high volatility by 28.51 points. Chemical holdings contributed +5.14/+4.39 points versus the two controls. Stock 688295 was ranked 97.82nd percentile by the deep signal on 22 July, then bought at about 3% and contributed roughly +0.89 points of active return. The deep strategy still trailed the market proxy by 4.51 points.')
    sm('<b>Reasonable interpretation.</b> Higher participation and specific stock selection are both consistent with the observed advantage. Industry P&amp;L is an accounting contribution, not a pure industry allocation effect or evidence of fundamental knowledge.')
    f(E+'/figures/02_case_market_styles.png','Lagged style proxies in the selected quarters. Values describe the observed market and are not independent causal effects. Source: attribution case data.',160)

    p(5,'Results','Counterexample: forecasts do not instantly change holdings')
    b('In 2024 Q1, the market proxy was up 1.56%, but small stocks lagged large stocks by 10.40 points and low volatility led high volatility by 14.23 points. The deep holdings were smaller, more volatile and less liquid on the measured proxies. Its return lagged the MSE and RankIC controls by 3.86 and 4.78 points.')
    t(['Existing position','2 Jan. deep percentile','21-day forecast','Realized label','Actual sale'],[
      ('002821','20.82','−3.33%','−18.48%','26 Jan.'),('300759','17.30','−3.57%','−23.98%','26 Jan.'),('688385','13.58','−3.88%','−28.28%','26 Jan.')],[1.1,1.4,1.15,1.09,1.03],title='A new annual signal with legacy holdings still in the portfolio.')
    f(E+'/figures/06_signal_execution_timing.png','January 2024 forecast and holdings chronology for the three legacy positions. The 2 January signal did not itself trigger a new allocation. Source: attribution evidence and executed ledger.',244)
    b('The next scheduled decision was 25 January, with sales at the following close. The three positions contributed about −2.05 percentage points combined during the quarter. The annual signal had already ranked them low; the portfolio carried them until the trading rule acted. This supports a timing explanation alongside the measured style exposures. It does not establish what an earlier sell would have achieved after changes in replacement positions, constraints and fees.')
    sm('Case selection is retrospective. The full quarterly record was kept; the three cases illustrate joint advantages and a counterexample. Style groups use lagged historical membership and observable endpoints. They are descriptive proxies, not published factor returns or a causal decomposition.')

    p(5,'Results','Training-window robustness with risk held fixed')
    b('The two alternatives roll S2 and S3 training origins to the later of 2012 and the forecast year minus 8 or 5 calendar years. For the 2026 model, origins begin in 2018 and 2021 respectively; both end with matured 2025 labels. S1 remains expanding. Context warm-up can precede the first eligible origin. Architecture, input, target, epoch budget, GARCH-X and trading rules are fixed; standardization and the development calibration are fit for each alternative.')
    models=['Expanding','Rolling8','Rolling5']
    for label,key in [('Primary test','primary_OOS'),('2026 confirmation','confirmation')]:
        t(['Training history','IC','RankIC','Net return','Ann. vol.','Sharpe','Max. DD'],[
            [row[0],n(wr[key][m]['IC']['mean'],4),n(wr[key][m]['RankIC']['mean'],4),*row[1:]] for m,row in zip(models,prows(wv,models,key))],
            [1.55,.79,.83,1.0,.90,.78,.92],title=label+(' (annualized net return).' if key=='primary_OOS' else ' (cumulative net return).'))
    f(W+'/figures/07_separate_period_wealth.png','Window comparisons under fixed GARCH-X. The 8-year model exactly matches expanding-history forecasts and NAV through 2020, when their eligible training histories coincide. Source: window experiment.',174)
    b('The 5-year window earned 10.75% annualized versus 9.45% for expanding history, and reduced drawdown from 30.26% to 27.26%, at higher annualized volatility. Its Sharpe gain of 0.051 has paired interval '+ci(wt['primary_OOS']['Rolling5']['Sharpe_difference_CI95'])+'. Both rolling windows had lower primary and confirmation IC; neither matched expanding-history 2026 net return. The 8-year window was weaker on the main portfolio metrics in both test periods.')
    sm('<b>Interpretation.</b> Shorter training may respond better to recent relationships, while longer history can support more market states. The experiment changes sample composition and scaling under the same update budget. The mixed, single-seed results do not establish a universally superior window; the expanding version remains the main specification.')

    p(6,'References','References and reproducibility')
    d.ref(1,'Shi, C. (2026). <i>STA4020 Final Project Guideline</i>. School of Data Science, Fall 2026. Course document and instructor-supplied data archive.')
    d.ref(2,'Ricequant. <i>RQData documentation and group data extracts</i>. Historical membership, prices, dated company information and benchmarks. Frozen extracts through 6 November 2026.','https://rqopen.ricequant.com/doc/rqdata/python/ricequant-index.html')
    d.ref(3,'Luo, Y., Yi, J., Zhang, J., &amp; Sun, S. (2026). <i>arXiv:2610.07006</i>, v1.','https://arxiv.org/abs/2610.07006')
    d.ref(4,'Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. <i>Journal of Econometrics</i>, 31, 307–327.','https://doi.org/10.1016/0304-4076(86)90063-1')
    d.ref(5,'Glosten, L. R., Jagannathan, R., &amp; Runkle, D. E. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. <i>Journal of Finance</i>, 48, 1779–1801.','https://doi.org/10.1111/j.1540-6261.1993.tb05128.x')
    d.ref(6,'Demarta, S., &amp; McNeil, A. J. (2005). The t copula and related copulas. <i>International Statistical Review</i>, 73, 111–129.','https://doi.org/10.1111/j.1751-5823.2005.tb00254.x')
    d.ref(7,'Rockafellar, R. T., &amp; Uryasev, S. (2002). Conditional value-at-risk for general loss distributions. <i>Journal of Banking &amp; Finance</i>, 26, 1443–1471.','https://doi.org/10.1016/S0378-4266(02)00271-6')
    d.ref(8,'Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. <i>Journal of Econometrics</i>, 160, 246–256.','https://doi.org/10.1016/j.jeconom.2010.03.034')
    d.ref(9,'Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. <i>Journal of Derivatives</i>, 3(2), 73–84.','https://doi.org/10.3905/jod.1995.407942')
    d.ref(10,'Christoffersen, P. F. (1998). Evaluating interval forecasts. <i>International Economic Review</i>, 39, 841–862.','https://doi.org/10.2307/2527341')
    d.ref(11,'Patton, A. J., Ziegel, J. F., &amp; Chen, R. (2019). Dynamic semiparametric models for expected shortfall (and value-at-risk). <i>Journal of Econometrics</i>, 211, 388–413.','https://doi.org/10.1016/j.jeconom.2018.10.008')
    d.ref(12,'Pickands, J. (1975). Statistical inference using extreme order statistics. <i>Annals of Statistics</i>, 3, 119–131.','https://doi.org/10.1214/aos/1176343003')
    sm('<b>Reproduction.</b> The source includes a SHA-256 manifest of the frozen inputs and the calculation for the paired 1/N comparison.')


def benchmark_bootstrap(d):
    import numpy as np
    import pandas as pd
    read=lambda m:pd.read_parquet(d.file(f'output/portfolio_v1/backtests/test/{m}_lambda2/nav.parquet'))
    a=read('GARCH_X'); b=read('Equal_weight'); assert a.date.equals(b.date) and a.rf_return.equals(b.rf_return)
    out={}; rng=np.random.default_rng(4020)
    for phase,mask in [('primary_OOS',a.date.dt.year.lt(2026)),('confirmation',a.date.dt.year.eq(2026))]:
        ix=np.flatnonzero(mask); ix=ix[1:] if phase=='primary_OOS' else ix
        r=a.net_return.to_numpy()[ix]; q=b.net_return.to_numpy()[ix]; rf=a.rf_return.to_numpy()[ix]; n=len(ix)
        x,y=r-rf,q-rf
        starts=rng.integers(0,n,size=(5000,int(np.ceil(n/63))))
        k=((starts[:,:,None]+np.arange(63))%n).reshape(5000,-1)[:,:n]
        sr=lambda v:v.mean(axis=-1)/v.std(axis=-1,ddof=1)*np.sqrt(252)
        cr=lambda v:np.prod(1+v,axis=-1)**(252/n)-1
        out[phase]={'dates':n,'sharpe_difference':float(sr(x)-sr(y)),'sharpe_ci':np.quantile(sr(x[k])-sr(y[k]),[.025,.975]).tolist(),
            'annualized_return_difference':float(cr(r)-cr(q)),'annualized_return_ci':np.quantile(cr(r[k])-cr(q[k]),[.025,.975]).tolist()}
    (d.HERE/'paired_equal_weight_statistics.json').write_text(d.json.dumps({'paired_circular_block_sessions':63,'draws':5000,'seed':4020,'results':out},indent=2),encoding='utf-8')
    return out
