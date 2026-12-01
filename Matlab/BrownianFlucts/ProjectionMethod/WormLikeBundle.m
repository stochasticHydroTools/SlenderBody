% Parameters for chain and mobility
function WormLikeBundle(seed,Fext0,Geo,nCLPerFib)
%seed=1;
%Fext0=-0.15;
%Geo='C';
addpath(genpath('../../'))
Nlinks=15;
nFib=8;
AllLinks=[];
% Cross link geometries
if (Geo=='S')
    CLincr = (Nlinks+1)/nCLPerFib;
    LinkLocs = [CLincr*(1:nCLPerFib)];
    LinkLocs(LinkLocs<=2)=[];
    for k=1:length(LinkLocs)
        AllLinks = [AllLinks [(0:nFib-1)*(Nlinks+1)+LinkLocs(k); [1:nFib-1 0]*(Nlinks+1)+LinkLocs(k)]];
    end
elseif (Geo=='C')
    if (nCLPerFib==2)
        AllLinks = [2+(0:Nlinks-2)*(Nlinks+2); 2+(1:Nlinks-1)*(Nlinks+2)];
    else
        AllLinks = [2+(0:Nlinks-2)*(Nlinks+2); 2+(1:Nlinks-1)*(Nlinks+2)];
        for iF=1:nFib-1
            AllLinks = [AllLinks [2+iF*(Nlinks+1)+(0:Nlinks-2)*(Nlinks+2); 2+iF*(Nlinks+1)+(1:Nlinks-1)*(Nlinks+2)]];
        end
    end
    AllLinks=unique(AllLinks','rows')';
    while (any( AllLinks(AllLinks>nFib*(Nlinks+1))))
    AllLinks(AllLinks>nFib*(Nlinks+1))=AllLinks(AllLinks>nFib*(Nlinks+1))-nFib*(Nlinks+1);
    end
end
%Fext0=-0.2;
r = 0.1; % radius of circle around which fibers go
dth = 2*pi/nFib;
th=(0:nFib-1)'*dth;
x0s = [r*cos(th) r*sin(th) zeros(nFib,1)];
clamp0=1;
%seed=1;
dt=2e-4;
nRuns=1;
ds = 1/Nlinks;
L = ds*Nlinks;
kbT = 4.1e-3; % pN * um
lp = 10*L;
K_b = lp*kbT;
a = 1e-2;
mu = 1;
implicit=1;
tf = 40;
nSt = (tf/dt);
saveEvery = max(1e-2/dt,1);
nSave = floor(1e-10+nSt/saveEvery);
rng(seed);
MaxIts = 10;
tol = 1e-10;

FailureRates = zeros(nRuns,1);
AllItCounts = zeros(nRuns,nSave);
AllEE  = zeros(nRuns,nSave*nFib);
Xpts=[];
zcoords=[];

for iRun=1:nRuns
% Initial state
tau = [ zeros(Nlinks,2) ones(Nlinks,1)];
x = [];
for iFib=1:nFib
    x=[x; reshape(([0 0 0; cumsum(ds*tau)])',[],1)+repmat(x0s(iFib,:)',Nlinks+1,1)];
end
nX = length(x);
LinkDists = zeros(1,size(AllLinks,2));
for iL=1:size(AllLinks,2)
    iPt = AllLinks(1,iL);
    jPt = AllLinks(2,iL);
    LinkDists(iL)=norm(x(3*iPt-2:3*iPt)-x(3*jPt-2:3*jPt));
end
Mobility = @(x) MobRPY(x,a,mu,ds);
GC = @(x) GradMat(x,clamp0,nFib,AllLinks);
cfcn = @(x) c(x,ds,clamp0,nFib,x0s,AllLinks,LinkDists);

% The energy matrix
EMat1 = WLCEnergyMatrix(K_b,Nlinks,ds);
EMat=[];
for iFib=1:nFib
    EMat = blkdiag(EMat,EMat1);
end

% Statistics
NumIts = zeros(nSave,1);
eedists = zeros(nFib*nSave,1);
nFail = 0;
nReallyFail = 0;
% For when Newton fails
opts=optimoptions(@fsolve,'OptimalityTolerance',1e-10,...
    'SpecifyObjectiveGradient',true,'Display','off');

% Gradient check
dx = rand(nX,1);
gc = GC(x)*dx;
for iEps=1:10
    trudiff = cfcn(x+10^(-iEps)*dx)/10^(-iEps);
    ers(iEps) = norm(trudiff-gc);
end
nC = length(cfcn(x));


% Unconstrained step
for iT=1:nSt
    Fex = zeros(nX,1);
    Fex(3*(Nlinks+1):(3*Nlinks+3):end)=Fext0;
    [xg,newtits,newtfail,allfail] = ...
        AdvanceProjection(x,dt,kbT,EMat,Mobility,GC,cfcn,...
         MaxIts,tol,nC,implicit,opts,Fex);
    if (newtfail)
        nFail=nFail+1;
        nReallyFail=nReallyFail+allfail;
    end
    x = xg;
    if (mod(iT,saveEvery)==0)
        NxPer = Nlinks+1;
        index = floor(1e-6+iT/saveEvery);
        NumIts(index)=newtits;
        xnow = reshape(x,3,[])';
        Xpts=[Xpts;xnow];
        for iFib=1:nFib
            eedists(iFib+nFib*(index-1))=norm(xnow((iFib-1)*NxPer+1,:)-xnow((iFib-1)*NxPer+NxPer,:));
        end
        zcoords = [zcoords; mean(xnow(NxPer:NxPer:end,3))];
        if (0)
        for iFib=1:nFib
            xthis = xnow((iFib-1)*NxPer+(1:NxPer),:);
            plot3(xthis(:,1),xthis(:,2),xthis(:,3),'-o')
            hold on
        end
        for iL=1:length(LinkDists)
            iPt = AllLinks(1,iL);
            jPt = AllLinks(2,iL);
            CLpts = [xnow(iPt,:);xnow(jPt,:)];
            plot3(CLpts(:,1),CLpts(:,2),CLpts(:,3),':k')
        end
        xlim([-0.25 0.25])
        ylim([-0.25 0.25])
        zlim([0 1])
        PlotAspect
        drawnow
        hold off
        end
    end
end
AllEE(iRun,:)=eedists;
FailureRates(iRun) = nFail/nSt;
AllItCounts(iRun,:)=NumIts;
end
save(strcat('Bundle',Geo,'NFib',num2str(nFib),'_nCL',num2str(nCLPerFib),'Fext',num2str(Fext0),'RPY',num2str(Nlinks),'_dt',...
    num2str(dt),'_',num2str(seed),'.mat'))
end

function EnergyMat = WLCEnergyMatrix(K_b,Nlinks,ds)
    N = Nlinks+1;
    EnergyMat = diff(eye(N+4),4);
    EnergyMat(:,[1 2 N+3 N+4]) = [];
    EnergyMat(1,1:3) = -1*[-1 2 -1];
    EnergyMat(2,1:4) = -1*[2 -5 4 -1];
    EnergyMat(end,end:-1:end-2) = -1*[-1 2 -1];
    EnergyMat(end-1,end:-1:end-3) = -1*[2 -5 4 -1];
    EnergyMat = K_b*kron(sparse(EnergyMat),eye(3))/ds^3;
end

function cdAll = c(x,ds,clamp0,nFib,x0s,AllLinks,LinkDists)
    if (size(x,2)==1)
        x=reshape(x,3,[])';
    end
    Nx = size(x,1)/nFib;
    cdAll=[];
    for iFib=1:nFib
        xThis = x((iFib-1)*Nx+(1:Nx),:);
        cd = zeros(Nx-1,1);
        for j=1:Nx-1
            cd(j) = norm(xThis(j+1,:)-xThis(j,:)).^2-ds^2;
        end
        % Clamping conditions (freeze first two pts)
        if (clamp0)
            cd(1)=[];
            cd=[cd;xThis(1,:)'-x0s(iFib,:)';xThis(2,:)'-x0s(iFib,:)'-[0;0;ds]];
        end
        cdAll=[cdAll;cd];
    end
    % Cross linking constraint
    if (~isempty(AllLinks))
        for iL=1:length(LinkDists)
            iPt = AllLinks(1,iL);
            jPt = AllLinks(2,iL);
            cdAll=[cdAll; norm(x(iPt,:)-x(jPt,:))^2-LinkDists(iL)^2];
        end
    end
end

function CAll = GradMat(x,clamp0,nFib,AllLinks)
    if (size(x,2)==1)
        x=reshape(x,3,[])';
    end
    Nx = size(x,1)/nFib;
    CAll=[];
    for iFib=1:nFib
        xThis = x((iFib-1)*Nx+(1:Nx),:);
        C = zeros(Nx-1,3*Nx);
        for j=1:Nx-1
            C(j,3*j-2:3*j)=2*(xThis(j,:)-xThis(j+1,:));
            C(j,3*j+1:3*j+3)=2*(xThis(j+1,:)-xThis(j,:));
        end
        % Clamping conditions
        if (clamp0)
            C(1,:)=[];
            C=[C;zeros(6,3*Nx)];
            for p=1:6
                C(Nx-2+p,p)=1;
            end
        end
        CAll=blkdiag(CAll,C);
    end
    % Cross linking constraint
    if (~isempty(AllLinks))
        for iL=1:size(AllLinks,2)
            iPt = AllLinks(1,iL);
            jPt = AllLinks(2,iL);
            CRow = zeros(1,3*Nx*nFib);
            dispv = x(iPt,:)-x(jPt,:);
            CRow(3*iPt-2:3*iPt)=2*dispv;
            CRow(3*jPt-2:3*jPt)=-2*dispv;
            CAll=[CAll;CRow];
        end
    end
end

function M = MobRPY(x,a,mu,ds)
    % Starting with free space RPY kernel
    if (size(x,2)==1)
        x=reshape(x,3,[])';
    end
    Nx = size(x,1);
    % tauavg = zeros(Nx,3);
    % for j=2:Nx-1
    %     tauavg(j,:)=(x(j+1,:)-x(j-1,:));
    % end
    % tauavg(1,:)=x(2,:)-x(1,:);
    % tauavg(Nx,:)=x(Nx,:)-x(end-1,:);
    % tauavg = tauavg./sqrt(sum(tauavg.*tauavg,2));
    % M = zeros(3*Nx);
    % for j=1:Nx
    %     M(3*j-2:3*j,3*j-2:3*j)=...
    %         log(a^(-2))/(8*pi*mu*ds)*(eye(3)+tauavg(j,:)'*tauavg(j,:));
    % end
    M = 1/(6*pi*mu*a)*eye(3*Nx);
    for i=1:Nx
        for j=i+1:Nx
            rvec = x(i,:)-x(j,:);
            mij =  RPYTot(rvec,a,mu);
            M(3*i-2:3*i,3*j-2:3*j) =mij;
            M(3*j-2:3*j,3*i-2:3*i) =mij;
        end
    end
   % M = RPYMatrixWithWall(x,mu, a);
end
