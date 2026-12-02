% Simulation of a particle orbitting an ellipse 
% x = (x,y) 
% c(x) = x^2/a^2+y^2/b^2-1
% M = I 
Dts = [0.5 0.2 0.1 0.05];
MeansByDt = zeros(length(Dts),1);
StdsByDt = zeros(length(Dts),1);
%iCondition=3;
MPProj=1;
for iDt=3%1:length(Dts)
rng(0);
doplot=1;
StiffSpring=0;
a = 1.25;
b = 0.8;
kbT = 1e-1;
EMat = [0 0; 0 0];
nX = 2;
nC = 1;
dt=Dts(iDt);
tf = 2;
nSt = (tf/dt);
tol = 1e-10;
MaxIts = 20;
saveEvery = max(1e-1/dt,1);
nSave = nSt/saveEvery;
nRepeats=floor(1e-6+100*0.25/dt^2);
MeanfStats= zeros(nRepeats,1);
nFail=0;

for kRep=1:nRepeats
nRuns = 1000;
dxh = pi/20;
edges = -pi:dxh:pi;
mps = (edges(1:end-1)+edges(2:end))*0.5;
PosCounts = zeros(nRuns,length(mps));
fStats = zeros(nRuns,1);
opts=optimoptions(@fsolve,'OptimalityTolerance',tol,...
    'SpecifyObjectiveGradient',true,'Display','off');

% Some preliminary plots
% tiledlayout(2,1,'Padding', 'none', 'TileSpacing', 'compact');
% nexttile(1)
tpl=(0:1000)'/1000*2*pi;
x = [a*cos(tpl) b*sin(tpl)];
% nc = sqrt(x(:,1).^2/a^4+x(:,2).^2/b^4);
%scatter(x(:,1),x(:,2),20,nc,'filled')
plot(x(:,1),x(:,2),'-k')
hold on
% hold on
% eps = 0.2;
% x2 = [a*sqrt(1+eps)*cos(tpl) b*sqrt(1+eps)*sin(tpl)];
% x3 = [a*sqrt(1-eps)*cos(tpl) b*sqrt(1-eps)*sin(tpl)];
% plot(x2(:,1),x2(:,2),':k')
% plot(x3(:,1),x3(:,2),':k')
% PlotAspect
% Look up table for s(theta)
tpl=(0:100000)'/100000*2*pi;
x = [a*cos(tpl) b*sin(tpl)];
difft = x(2:end,:)-x(1:end-1,:);
difft=sqrt(sum(difft.*difft,2));
arclength_t = [0;cumsum(difft)];
aEdges = (0:length(edges)-1)/(length(edges)-1)*arclength_t(end);
dxAL = arclength_t(end)/(length(aEdges)-1);
mpsAL = (aEdges(1:end-1)+aEdges(2:end))*0.5;
PosCountsAL = zeros(nRuns,length(mps));
nc = sqrt(4*x(:,1).^2/a^4+4*x(:,2).^2/b^4);
H = HessMat(a,b);
if (MPProj ||iCondition==2)
    H = zeros(2);
end

for iRun=1:nRuns
% Start at a random place on the ellipse
tst = 0*2*pi;
x = [a*cos(tst); b*sin(tst)];
NumIts = zeros(nSave,1);
Allx = zeros(nSave,2);

for iT=1:nSt
    [xg,xtilde,newtits,newtfail,matfail] = ...
        AdvanceProjectionTwo(x,dt,kbT,EMat,@(x)Mobility(x),@(x) GradMat(x,a,b),@(x) c(x,a,b),...
        MaxIts,tol,nC,StiffSpring,MPProj,H,opts);

    if (doplot)
        PlotPtsDirection(x,xtilde,Colors(3,:),0)
        hold on
        PlotPtsDirection(xtilde,xg,Colors(3,:),0)
        plot([x(1) xg(1)],[x(2) xg(2)],':o','Color',Colors(1,:),'MarkerFaceColor',Colors(1,:))
    end
    x = xg;

    if (mod(iT,saveEvery)==0)
        index = iT/saveEvery;
        Allx(index,:)=x;
        NumIts(index)=newtits;
    end
    if (newtfail)
        nFail=nFail+1;
    end
end
%t=atan2(Allx(:,2)/b,Allx(:,1)/a);
%t(t<0)=t(t<0)+2*pi;
%t=t(end/2+1:end);
tend = atan2(x(2)/b,x(1)/a);
fStats(iRun)=cos(tend)^2;
%arcLent = interp1(tpl,arclength_t,t);
%PosCounts(iRun,:)=histcounts(t,edges)/(nSave/2*dxh);
%PosCountsAL(iRun,:)=histcounts(arcLent,aEdges)/(nSave/2*dxAL);
%ItCounts(iRun,:)=histcounts(NumIts,0:MaxIts)/(nSave/2);
end
MeanfStats(kRep)=mean(fStats);

if (0)
% Live movie
f=figure;
tiledlayout(1,2,'Padding', 'none', 'TileSpacing', 'compact');
alpha_values = normalize(1:1000, 'range', [0.1, 1]);

for iT=1:1000
    nexttile(1)
    hold off
    plot(a*cos(tpl),b*sin(tpl),'-k')
    hold on
    s=scatter(Allx(10:10:10*iT,1),Allx(10:10:10*iT,2),50,[0 0.447 0.741],'filled');
    s.AlphaData = 0.1+0.75*(1:iT)'/1000*0.9;
    s.AlphaData = logspace(log10(0.1),log10(0.9),iT);
    s.MarkerFaceAlpha = 'flat';
    title('Trajectory')
    pbaspect([3 2 1])
    xlim([-1.5 1.5])
    ylim([-1 1])
    xlabel('$x$','interpreter','latex')
    ylabel('$y$','interpreter','latex')
    nexttile(2)
    histogram(arcLent(10:10:10*iT),aEdges(1:2:end))
    xlim([0 aEdges(end)])
    title('Arclength coordinates')
    pbaspect([3 2 1])
    ylim([0 80])
    xlabel('$s$','interpreter','latex')
    ylabel('Count')
    set(gcf, 'Color', 'w');
    set(gca, 'Color', 'w');
    movieframes(iT)=getframe(f);
end
v=VideoWriter("EllipseWalkI.avi")
v.FrameRate=150;
open(v)
v.writeVideo(movieframes)
close(v)
end
end
MeansByDt(iDt) = mean(MeanfStats)
StdsByDt(iDt) = 2*std(MeanfStats)/sqrt(nRepeats)
end
save("ParticleEllipseTrans.mat")
return

nexttile(1)
MC = mean(PosCountsAL);
SC = 2*std(PosCountsAL)/sqrt(nRuns);
Colors=get(gca,'ColorOrder');
cIndex=1;
fill([mpsAL, fliplr(mpsAL)], [MC-SC, fliplr(MC+SC)],...
    Colors(cIndex,:), 'FaceAlpha', 0.2, 'linestyle', 'none');
hold on
plot(mpsAL,MC,'-','Color',Colors(cIndex,:),'LineWidth',2)
hold on
dx=1e-3;
%plot(xv,pdfEn,'-k')
%plot([-pi pi],1/(2*pi)*[1 1],'-k')
ncinv = 1./nc;
ncinv = ncinv/pi;
tplAL = interp1(arclength_t,tpl,mpsAL);
%plot(arclength_t,ncinv,':')
CountsByCondition{iCondition}=PosCountsAL;
save('IdentityMobility.mat')
%end


function cd = c(x,a,b)
    cd = x(1)^2/a^2+x(2)^2/b^2-1;
end

function C = GradMat(x,a,b)
    C = [2*x(1)/a^2 2*x(2)/b^2];
end

function H = HessMat(a,b)
    H = [2/a^2 0; 0 2/b^2];
end

function M = Mobility(x)
    M = [1 0; 0 1+x(2)];
end

function PlotPtsDirection(x1,x2,color,fillface)
    if (~fillface)
        plot([x1(1) x2(1)],[x1(2) x2(2)],':o','Color',color)
    else
        plot([x1(1) x2(1)],[x1(2) x2(2)],':o','Color',color,'MarkerFaceColor',color)
    end
    mp = (x1+x2)/2;
    dir = (x2-x1);
    quiver(x1(1),x1(2),dir(1),dir(2),'Color',color,'LineWidth',1)
end

function [xg,xtilde,newtits,newtfail,matfail] = ...
    AdvanceProjectionTwo(x,dt,kbT,EMat,Mobility,CMat,cfcn,...
    MaxIts,tol,nC,StiffSpring,MPProj,H,opts)
    nX = length(x);
    M = Mobility(x);
    Mhalf = chol(M)';
    nW = 1;
    delta = 1e-5; % RFD
    
    divM = zeros(nX,1);
    for iP=1:nW
        w1 = randn(nX,1);
        xr = x + delta*w1;
        Mu = Mobility(xr);
        divM = divM + 1/(nW*delta)*(Mu-M)*w1;
    end
    divMtru = divM;

    % Take unconstrained step 
    W = randn(nX,1);
    ExPart = dt*kbT*divMtru+sqrt(2*dt*kbT)*Mhalf*W;
    if (StiffSpring>0)
        xg = x + ExPart - dt*StiffSpring*cfcn(x)*M*CMat(x)';
        newtits=0;
        newtfail=0;
        matfail=0;
    else
        xtilde = x - dt*M*EMat*x + ExPart;

        % Half step
        if (MPProj)
            xHalf = x + sqrt(kbT*dt/2)*Mhalf*W;
        else
            xHalf = x;
            % Add the extra potential
            gc = CMat(x)';
            xtilde = xtilde - dt*kbT*M*H*gc/norm(gc)^2;
        end
        Mhalf = Mobility(xHalf);
        Chalf = CMat(xHalf);

        % Nonlinear system for the projection
        % x - xtilde + Mhalf*Chalf'*lambda = 0 
        % c(x) = 0
        % Newton solve
        [xg,newtits,newtfail] = NewtonSolveProjection(xtilde,xtilde,CMat,cfcn,...
            Mhalf,Chalf,MaxIts,tol,nC);
        matfail=0;
        if (newtfail)
            % Matlab default
            NLFcn = @(x) NonLinSys(x,xtilde,Mhalf,Chalf,CMat,cfcn);
            [xnlsolve,~,exitflag] = fsolve(NLFcn,[x;zeros(nC,1)],opts);
            xg = xnlsolve(1:nX);
            if (exitflag<=0)
                matfail=1;
            end
        end
    end
end

% Nonlinear system for the projection
% x - xtilde + Mhalf*Chalf'*lambda = 0 
% c(x) = 0
function [xg,it,fail] = NewtonSolveProjection(x0,xtilde,...
    GradFcn,cfcn,Mhalf,Chalf,MaxIts,tol,nC)
    xg = x0;
    nX = length(x0);
    lam = zeros(nC,1);
    Allresids = zeros(MaxIts,1);
    fail=1;
    for it=1:MaxIts
        % Compute the gradient and Hessian at x
        C = GradFcn(xg);
        J = [eye(nX) -Mhalf*Chalf'; C zeros(nC)];
        ceqc=cfcn(xg);
        resid = [(xg-xtilde) - Mhalf *Chalf'*lam;ceqc ];
        er=norm(resid);
        Allresids(it)=er;
        if (er > tol)
            newsol = [xg;lam] - J \ resid;
            xg = newsol(1:nX);
            lam = newsol(nX+1:end);
        else
            fail=0;
            break;
        end
    end
end

function [val,J] = NonLinSys(xin,xtilde,Mhalf,Chalf,CMat,cfcn)
    nX = length(xtilde);
    x = xin(1:nX);
    lam = xin(nX+1:end);
    val = [(x-xtilde) - Mhalf *Chalf'*lam; cfcn(x)];
    C = CMat(x);
    J = [eye(length(x)) -Mhalf*Chalf'; C zeros(length(lam))];
end
