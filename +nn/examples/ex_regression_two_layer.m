nn.startup

% Synthetic regression
N=300; 
D=2; 
X=randn(N,D);
trueW=[3;-2]; 
trueb=0.5; 
y=X*trueW + trueb + 0.3*randn(N,1);

% Standardize inputs (good habit)
mu=mean(X,1); 
sg=std(X,[],1); 
sg(sg==0)=1; 
Xn=(X-mu)./sg;


% Split
perm=randperm(N); 
ntr=round(0.8*N);
Xtr=Xn(perm(1:ntr),:); 
ytr=y(perm(1:ntr),:);
Xva=Xn(perm(ntr+1:end),:); 
yva=y(perm(ntr+1:end),:);

% Build model: D -> H -> 1
H=16;
net = nn.Model({ ...
    nn.layers.Linear(D,H,"he"), ...
    nn.activations.ReLU(), ...
    nn.layers.Linear(H,1,"he") ...
});

hist = nn.fit(net, Xtr, ytr, Xva, yva, 'Epochs', 600, 'BatchSize', 32, 'LR', 0.05);

yhat = nn.predict(net, Xva);
val_mse = mean((yhat - yva).^2);
fprintf('Validation MSE: %.4f\n', val_mse);

figure; 
plot(hist.train_loss,'LineWidth',1.5); 
hold on; 
plot(hist.val_loss,'LineWidth',1.5);
grid on; 
xlabel("Epochs"); 
ylabel("MSE"); 
legend("train", "val"); 
title('Training history');

figure;
scatter(yva, yhat, 40, 'filled'); grid on;
xlabel('True y'); ylabel('Predicted y');
title('Validation: Predicted vs True');
hold on;
plot([min(yva) max(yva)], [min(yva) max(yva)], 'r--','LineWidth',1.5); % perfect line

% Grid of x1, x2
[x1g, x2g] = meshgrid(linspace(min(X(:,1)), max(X(:,1)), 50), ...
                      linspace(min(X(:,2)), max(X(:,2)), 50));
Xg = [x1g(:), x2g(:)];
yg_true = Xg*trueW + trueb;               % ground-truth noiseless surface
yg_pred = nn.predict(net, Xg);            % model prediction

% Reshape
yg_true = reshape(yg_true, size(x1g));
yg_pred = reshape(yg_pred, size(x1g));

% Plot side by side
figure;
subplot(1,2,1);
surf(x1g, x2g, yg_true, 'EdgeColor','none'); 
title('True surface'); xlabel('x1'); ylabel('x2'); zlabel('y'); view(135,30);
subplot(1,2,2);
surf(x1g, x2g, yg_pred, 'EdgeColor','none'); 
title('Predicted surface'); xlabel('x1'); ylabel('x2'); zlabel('y'); view(135,30);

R2 = 1 - sum((yva - yhat).^2)/sum((yva - mean(yva)).^2);
fprintf('Validation MSE: %.4f | R^2: %.3f\n', val_mse, R2);
