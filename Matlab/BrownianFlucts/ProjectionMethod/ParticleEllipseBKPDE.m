% Backward Kolmogorov equation for the particle in the circle
% Grid domain
dt = 1e-5;
tf = 2;

a=1.25;
b=0.8;
kbT = 1e-1;
N = 200;
dth = 2*pi/N;
th = (0:N-1)'*dth;
u = cos(th).^2;
DCoeffs = zeros(N,1);
DSqCoeffs = zeros(N,1);
for p=1:N
    DCoeffs(p)=kbT*DerivCoeff(th(p),a,b);
    DSqCoeffs(p)=kbT*SecDerivCoeff(th(p),a,b);
end
% Differentiation matrices (Fourier)
Fhat = dftmtx(N);
k1 = [0:N/2-1 -N/2:-1];
kd = 1i*k1;
kd(N/2+1)=0;
D = real(conj(Fhat)*diag(kd)*Fhat/N);
DSq = real(conj(Fhat)*diag(-k1.^2)*Fhat/N);

FPrimeMat = diag(DCoeffs)*D;
FSecPrimeMat = diag(DSqCoeffs)*DSq;

% Precompute
nSt = floor(1e-5+tf/dt);
%uvals = zeros(N,nSt+1);
%uvals(:,1)=u;
ImpMatInv = (eye(N)-dt*FSecPrimeMat)^(-1);
for iT=1:nSt
    u = ImpMatInv*(u+dt*FPrimeMat*u);
    %uvals(:,iT+1)=u;
end

% Estimate error 
u(1)


function val = DerivCoeff(th,a,b)
    val = (cos(th)*(b^3*cos(th)^2 - 2*sin(th)*(1 + b*sin(th))*(a^2 - b^2 + a^2*b*sin(th))))...
        /(b^2*cos(th)^2 + a^2*sin(th)^2*(1 + b*sin(th)))^2;
end

function val = SecDerivCoeff(th,a,b)
    val = (1 + b*sin(th))/(b^2*cos(th)^2 + a^2*sin(th)^2*(1 + b*sin(th)));
end