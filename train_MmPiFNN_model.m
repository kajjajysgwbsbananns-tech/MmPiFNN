% ========== train_MmPiFNN_model.m ==========
function model = train_MmPiFNN_model(X_train, Y_train, td_train, tf_train, sp_train, ...
                                  X_val, Y_val, ~, ~, ~)

%% 参数设置
numClasses = numel(unique(Y_train));
inputSize = size(X_train,2);
hiddenSize = 64;

% 转换为 dlarray
X_train = dlarray(single(X_train'),'CB');
Y_train = onehotencode(categorical(Y_train), 2);
Y_train = dlarray(single(Y_train'),'CB');

td_train = dlarray(single(td_train'),'CB');
tf_train = dlarray(single(tf_train'),'CB');
sp_train = dlarray(single(sp_train'),'CB');

X_val = dlarray(single(X_val'),'CB');
Y_val_onehot = onehotencode(categorical(Y_val), 2);
Y_val_dl = dlarray(single(Y_val_onehot'),'CB');

% td_val = dlarray(single(td_val'),'CB');
% tf_val = dlarray(single(tf_val'),'CB');
% sp_val = dlarray(single(sp_val'),'CB');

%% 网络结构
layers = [
    featureInputLayer(inputSize,'Normalization','none','Name','input')
    fullyConnectedLayer(hiddenSize,'Name','fc1')
    reluLayer('Name','relu1')
    fullyConnectedLayer(hiddenSize,'Name','fc2')
    reluLayer('Name','relu2')
    fullyConnectedLayer(numClasses,'Name','fc_out')
    softmaxLayer('Name','softmax')];
lgraph = layerGraph(layers);
model = dlnetwork(lgraph);

%% 训练参数
maxEpochs = 100;
learnRate = 1e-3;
miniBatchSize = 32;
numSamples = size(X_train,2);

trailingAvg = []; trailingAvgSq = [];
weightLog = zeros(maxEpochs, 4);  

% 投影矩阵初始化
d_fusion = size(X_train,1);
d_m = size(td_train,1);
P_td = dlarray(randn(d_fusion, d_m, 'single'));
P_tf = dlarray(randn(d_fusion, d_m, 'single'));
P_sp = dlarray(randn(d_fusion, d_m, 'single'));

% 初始化权重
beta = 1.0; lambda1 = 1.0; lambda2 = 1.0; lambda3 = 1.0;

% Early stopping 参数
bestValLoss = inf; patience = 10; patienceCount = 0;

% DWA 初始化
T = 1.5;
Lhist = nan(maxEpochs, 5);  
trainLossLog = zeros(maxEpochs, 1);
valLossLog = zeros(maxEpochs, 1);
valAccLog  = zeros(maxEpochs, 1);
trainAccLog = zeros(maxEpochs, 1);  

%% 主训练循环
for epoch = 1:maxEpochs
    idx = randperm(numSamples);
    X = X_train(:,idx); Y = Y_train(:,idx);
    td = td_train(:,idx); tf = tf_train(:,idx); sp = sp_train(:,idx);

    epochLoss = 0;
    for i = 1:miniBatchSize:numSamples
        batchIdx = i:min(i+miniBatchSize-1, numSamples);
        Xb = X(:,batchIdx); Yb = Y(:,batchIdx);
        tdb = td(:,batchIdx); tfb = tf(:,batchIdx); spb = sp(:,batchIdx);

        [loss, grads, P_td, P_tf, P_sp] = dlfeval(@modelLoss, model, Xb, Yb, ...
            tdb, tfb, spb, P_td, P_tf, P_sp, beta, lambda1, lambda2, lambda3);
        epochLoss = epochLoss + double(extractdata(loss));
        [model, trailingAvg, trailingAvgSq] = adamupdate(model, grads, ...
            trailingAvg, trailingAvgSq, epoch, learnRate);

        % 分项损失记录
        [Ldata, Lmc, Lphys1, Lphys2, Lphys3] = separateLoss(model, Xb, Yb, ...
            tdb, tfb, spb, P_td, P_tf, P_sp);
        Lhist(epoch, :) = [Ldata, Lmc, Lphys1, Lphys2, Lphys3];
    end

    trainLossLog(epoch) = epochLoss./(10^8);

   %% 训练集精度计算
    [~, trueIdx_train] = max(double(Y), [], 1);  
    
    % 计算训练集的精度
    Y_pred_train = forward(model, X);
    [~, predIdx_train] = max(extractdata(Y_pred_train), [], 1); 
    
    trainAcc = mean(predIdx_train(:) == trueIdx_train(:));  
    trainAccLog(epoch) = trainAcc;

    % === 验证集评估 ===
    Y_pred_val = forward(model, X_val);
    valLoss = crossentropy(Y_pred_val, Y_val_dl);
    valLossLog(epoch) = double(extractdata(valLoss));


    [~, predIdx] = max(extractdata(Y_pred_val), [], 1);
    valAcc = mean(predIdx(:) == double(Y_val(:)));
    valAccLog(epoch) = valAcc;
    weightLog(epoch, :) = [beta, lambda1, lambda2, lambda3];


    fprintf('Epoch %3d | TrainLoss: %.2e | ValLoss: %.2e | trainAcc: %.2f%% | ValAcc: %.2f%% | β=%.2f λ1=%.2f λ2=%.2f λ3=%.2f\n', ...
        epoch, epochLoss./(8^9), valLossLog(epoch), 100*trainAcc, 100*valAcc, beta, lambda1, lambda2, lambda3);

    % === DWA 动态权重分配 ===
    if epoch >= 3
        r = Lhist(epoch-1,:) ./ (Lhist(epoch-2,:) + 1e-6);
        w_raw = exp(r / T);
        w_norm = 5 * w_raw / sum(w_raw);
        beta    = w_norm(2);
        lambda1 = w_norm(3);
        lambda2 = w_norm(4);
        lambda3 = w_norm(5);
    end

    % === Early stopping ===
    if valLossLog(epoch) < bestValLoss
        bestValLoss = valLossLog(epoch);
        bestModel = model;
        patienceCount = 0;
    else
        patienceCount = patienceCount + 1;
        if patienceCount >= patience
            fprintf('🛑 Early stopping at epoch %d (no improvement for %d rounds)\n', epoch, patience);
            break;
        end
    end
end

%% 绘图
figure;
% subplot(2,1,1);
% plot(1:epoch, trainLossLog(1:epoch), '-o'); hold on;
% plot(1:epoch, valLossLog(1:epoch), '-x');
% xlabel('Epoch'); ylabel('Loss');
% legend('Train Loss','Val Loss'); grid on; title('Loss Curves');
% 
% subplot(2,1,2);
plot(1:epoch, valAccLog(1:epoch), 'r');
hold on;
plot(1:epoch, trainAccLog(1:epoch), 'b');
xlabel('Epoch','FontSize',12,'FontName','Times New Roamn'); ylabel('Precision','FontSize',12,'FontName','Times New Roamn'); grid on; 
legend('Validation Precision', 'Training Precision', 'Location', 'best','FontName','Times New Roamn');
timestamp = datestr(now, 'yyyymmdd_HHMMSS');
log_dir = 'logs';
if ~exist(log_dir, 'dir'); mkdir(log_dir); end
log_filename = fullfile(log_dir, ['DeepShip_360_train_log_' timestamp '.mat']);
save(log_filename, ...
    'trainLossLog', 'valLossLog', 'valAccLog', 'trainAccLog',...
    'bestModel', 'bestValLoss', 'maxEpochs', 'learnRate', ...
    'Lhist', 'T', 'weightLog', ...
    'beta', 'lambda1', 'lambda2', 'lambda3');

fprintf('✅ 训练日志和最佳模型已保存至文件: %s\n', log_filename);
model = bestModel;
end