%% dq impedance model of a grid-following inverter connected to an RL grid
% Toolbox-free MATLAB R2023a script.
% Model: L-filter + PI current controller + series RL grid impedance.
% Sign convention: inverter current injection is positive toward the grid.
% A positive PCC-voltage perturbation causes delta_i_inj = -Yc * delta_v_pcc.

clear; close all; clc;

%% Parameters
f0 = 50;                         % grid fundamental frequency [Hz]
w0 = 2*pi*f0;                   % fundamental angular frequency [rad/s]
Lf = 2.5e-3;                    % inverter-side filter inductance [H]
Rf = 0.15;                      % filter resistance [Ohm]
Lg = 0.8e-3;                    % grid Thevenin inductance [H]
Rg = 0.08;                      % grid Thevenin resistance [Ohm]
fc_i = 500;                     % target current-loop bandwidth [Hz]
wc_i = 2*pi*fc_i;
Kp = Lf*wc_i;                   % PI proportional gain [V/A]
Ki = Rf*wc_i;                   % PI integral gain [V/(A*s)]

fprintf('PI gains: Kp = %.4f V/A, Ki = %.4f V/(A*s)\n',Kp,Ki);

%% Converter dq output impedance and grid dq impedance
% With decoupling feedforward assumed ideal, the two converter axes share
% Zc(s) = Rf + s*Lf + Kp + Ki/s.
% Converter injection admittance has a negative sign under this convention:
% delta_i_inj = -Yc(s)*delta_v_pcc, where Yc=1/Zc.
f = logspace(0,4.7,1600);       % 1 Hz to about 50 kHz
w = 2*pi*f;
s = 1j*w;
Zc = Rf + s*Lf + Kp + Ki./s;
Yc = 1./Zc;

% Grid impedance matrix in synchronous dq coordinates:
% Zg = [Rg+s*Lg, -w0*Lg; w0*Lg, Rg+s*Lg].
zG = Rg + s*Lg;
Zg_pos = zG + 1j*w0*Lg;         % one eigenvalue of Zg(jw)
Zg_neg = zG - 1j*w0*Lg;         % the other eigenvalue
lambda_pos = Zg_pos.*Yc;        % eigenloci of minor-loop matrix Zg*Yc
lambda_neg = Zg_neg.*Yc;
detReturn = (1 + lambda_pos).*(1 + lambda_neg); % det(I + Zg*Yc)

%% Closed-loop characteristic polynomial and poles
% det(Zc*I + Zg)=0. Multiplying out the PI denominator gives
% A(s)^2 + (w0*Lg*s)^2 = 0,
% A(s)=(Lf+Lg)s^2+(Rf+Rg+Kp)s+Ki.
A = [Lf+Lg, Rf+Rg+Kp, Ki];
charPoly = conv(A,A);
charPoly(3) = charPoly(3) + (w0*Lg)^2;
clPoles = roots(charPoly);

fprintf('\nClosed-loop characteristic poles [rad/s]:\n');
disp(clPoles);
if all(real(clPoles) < 0)
    fprintf('Result: all modeled closed-loop poles are in the left half-plane.\n');
else
    fprintf('Result: at least one modeled closed-loop pole is not in the left half-plane.\n');
end

% Distance of the sampled minor-loop eigenloci to the critical point -1.
allDistances = [abs(1+lambda_pos), abs(1+lambda_neg)];
[dmin, idxMin] = min(allDistances);
idxMin = mod(idxMin-1,numel(f)) + 1;
fmin = f(idxMin);
fprintf('Minimum sampled distance of eigenloci to -1: %.4g at approximately %.3g Hz.\n',dmin,fmin);

%% Figure 1: impedance magnitudes
fig1 = figure('Color','w','Name','dq impedance magnitudes');
semilogx(f,20*log10(abs(Zc)),'LineWidth',1.7); hold on;
semilogx(f,20*log10(abs(Zg_pos)),'LineWidth',1.7);
grid on; xlabel('Frequency [Hz]'); ylabel('Magnitude [dB Ohm]');
title('Converter closed-loop impedance and grid impedance');
legend('|Z_c|','|Z_{g,+}|','Location','best');

%% Figure 2: generalized Nyquist eigenloci
fig2 = figure('Color','w','Name','minor-loop eigenloci');
plot(real(lambda_pos),imag(lambda_pos),'LineWidth',1.7); hold on;
plot(real(lambda_neg),imag(lambda_neg),'LineWidth',1.7);
plot(-1,0,'rx','MarkerSize',12,'LineWidth',2);
axis equal; grid on; xlabel('Real'); ylabel('Imaginary');
title('Eigenloci of L(jw) = Z_g(jw)Y_c(jw)');
legend('\lambda_1(L)','\lambda_2(L)','Critical point -1','Location','best');

%% Figure 3: time response to a grid-voltage disturbance
% Closed-loop state x = [id iq xi_d xi_q]^T, with xi_dot = i.
% The disturbance is a 10-V d-axis step in the Thevenin grid voltage.
Ltot = Lf + Lg;
Rtot = Rf + Rg + Kp;
J = [0 -1; 1 0];
Aii = -(Rtot*eye(2) + w0*Lg*J)/Ltot;
Aixi = -(Ki/Ltot)*eye(2);
Astate = [Aii, Aixi; eye(2), zeros(2)];
Bstate = [-eye(2)/Ltot; zeros(2)];
Cstate = [eye(2), zeros(2)];

% Exact zero-order-hold discretization using matrix exponential (base MATLAB).
dt = 10e-6;
Tend = 0.06;
t = (0:dt:Tend)';
Ad = expm(Astate*dt);
Bd = Astate\((Ad-eye(4))*Bstate);
x = zeros(4,1);
i_dq = zeros(2,numel(t));
for k = 1:numel(t)
    if t(k) >= 0.005
        vg = [10;0];
    else
        vg = [0;0];
    end
    i_dq(:,k) = Cstate*x;
    x = Ad*x + Bd*vg;
end

fig3 = figure('Color','w','Name','grid voltage disturbance response');
plot(t*1e3,i_dq(1,:),'LineWidth',1.7); hold on;
plot(t*1e3,i_dq(2,:),'LineWidth',1.7);
grid on; xlabel('Time [ms]'); ylabel('Current perturbation [A]');
title('Current response to a 10-V d-axis grid-voltage step');
legend('\Delta i_d','\Delta i_q','Location','best');

%% Save figures beside this script
scriptDir = fileparts(mfilename('fullpath'));
if isempty(scriptDir), scriptDir = pwd; end
exportgraphics(fig1,fullfile(scriptDir,'impedance_bode.png'),'Resolution',180);
exportgraphics(fig2,fullfile(scriptDir,'minor_loop_nyquist.png'),'Resolution',180);
exportgraphics(fig3,fullfile(scriptDir,'grid_step_response.png'),'Resolution',180);
fprintf('\nFigures saved in: %s\n',scriptDir);

