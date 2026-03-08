import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel, BertConfig


class DomainAdaptiveEmbedding(nn.Module):
    def __init__(self, base_vocab_size, csrc_dict_size, embedding_dim=768):
        super().__init__()
        self.base_embeddings = nn.Embedding(base_vocab_size, embedding_dim)
        self.csrc_embeddings = nn.Embedding(csrc_dict_size, embedding_dim)
        self.domain_gate = nn.Linear(embedding_dim * 2, embedding_dim)
        self.layer_norm = nn.LayerNorm(embedding_dim)

    def forward(self, input_ids, csrc_ids):
        base_emb = self.base_embeddings(input_ids)
        csrc_emb = self.csrc_embeddings(csrc_ids)

        combined = torch.cat([base_emb, csrc_emb], dim=-1)
        gate = torch.sigmoid(self.domain_gate(combined))

        enhanced_emb = gate * base_emb + (1 - gate) * csrc_emb
        return self.layer_norm(enhanced_emb)


class MultiScaleCNN(nn.Module):
    def __init__(self, in_channels, out_channels=256):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels, out_channels, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(in_channels, out_channels, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(out_channels * 3)
        self.conv_final = nn.Conv1d(out_channels * 3, out_channels, kernel_size=1)
        self.bn2 = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        x1 = F.relu(self.conv1(x))
        x2 = F.relu(self.conv2(x))
        x3 = F.relu(self.conv3(x))

        combined = torch.cat([x1, x2, x3], dim=1)
        normalized = self.bn1(combined)
        return self.bn2(F.relu(self.conv_final(normalized)))


class HierarchicalFeatureFusion(nn.Module):
    def __init__(self, bert_dim, cnn_dim, num_heads=8):
        super().__init__()
        self.bert_proj = nn.Linear(bert_dim, cnn_dim)
        self.cnn_proj = nn.Linear(cnn_dim, cnn_dim)
        self.attention = nn.MultiheadAttention(cnn_dim, num_heads, batch_first=True)
        self.gate_linear = nn.Linear(cnn_dim * 2, cnn_dim)
        self.layer_norm = nn.LayerNorm(cnn_dim)

    def forward(self, bert_output, cnn_output):
        bert_proj = self.bert_proj(bert_output)
        cnn_proj = self.cnn_proj(cnn_output)

        attn_output, _ = self.attention(
            query=bert_proj,
            key=cnn_proj,
            value=cnn_proj
        )

        combined = torch.cat([attn_output, cnn_proj], dim=-1)
        gate = torch.sigmoid(self.gate_linear(combined))

        fused = gate * attn_output + (1 - gate) * cnn_proj
        return self.layer_norm(fused)


class IndustryCalibration(nn.Module):
    def __init__(self, num_industries, feature_dim, hidden_dim=128):
        super().__init__()
        self.industry_emb = nn.Embedding(num_industries, feature_dim)
        self.calibration_net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim),
            nn.Sigmoid()
        )
        self.industry_attention = nn.MultiheadAttention(feature_dim, 4, batch_first=True)

    def forward(self, features, industry_ids):
        industry_emb = self.industry_emb(industry_ids).unsqueeze(1)

        # 行业注意力加权
        attn_output, _ = self.industry_attention(
            query=features.unsqueeze(1),
            key=industry_emb,
            value=industry_emb
        )

        # 特征校准
        calibration_factors = self.calibration_net(attn_output.squeeze(1))
        return features * calibration_factors


class BERT_CNN_Hybrid(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        # 领域自适应嵌入层
        self.domain_embedding = DomainAdaptiveEmbedding(
            base_vocab_size=config.base_vocab_size,
            csrc_dict_size=config.csrc_dict_size,
            embedding_dim=config.hidden_size
        )

        # BERT编码器
        bert_config = BertConfig(
            vocab_size=config.base_vocab_size + config.csrc_dict_size,
            hidden_size=config.hidden_size,
            num_hidden_layers=config.num_hidden_layers,
            num_attention_heads=config.num_attention_heads,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            hidden_dropout_prob=config.hidden_dropout_prob,
            attention_probs_dropout_prob=config.attention_probs_dropout_prob,
            max_position_embeddings=config.max_position_embeddings,
            type_vocab_size=config.type_vocab_size,
            initializer_range=config.initializer_range
        )
        self.bert = BertModel(bert_config)

        # CNN特征提取器
        self.cnn = MultiScaleCNN(
            in_channels=config.hidden_size,
            out_channels=config.cnn_channels
        )

        # 分层特征融合
        self.feature_fusion = HierarchicalFeatureFusion(
            bert_dim=config.hidden_size,
            cnn_dim=config.cnn_channels
        )

        # 行业异质性校准
        self.industry_calibration = IndustryCalibration(
            num_industries=config.num_industries,
            feature_dim=config.cnn_channels
        )

        # 风险预测层
        self.risk_predictor = nn.Sequential(
            nn.Linear(config.cnn_channels, config.cnn_channels // 2),
            nn.ReLU(),
            nn.Dropout(config.classifier_dropout),
            nn.Linear(config.cnn_channels // 2, 1),
            nn.Sigmoid()
        )

        # 文本属性预测（可读性/模糊性）
        self.text_attr_predictor = nn.ModuleDict({
            'fog': nn.Sequential(
                nn.Linear(config.cnn_channels, 64),
                nn.ReLU(),
                nn.Linear(64, 1)
            ),
            'ambig': nn.Sequential(
                nn.Linear(config.cnn_channels, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
                nn.Sigmoid()
            )
        })

        self.init_weights()

    def init_weights(self):
        # 初始化领域特定嵌入
        nn.init.normal_(self.domain_embedding.csrc_embeddings.weight,
                        mean=0.0,
                        std=self.config.initializer_range)

        # 初始化行业校准网络
        for module in self.industry_calibration.modules():
            if isinstance(module, nn.Linear):
                module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
                if module.bias is not None:
                    module.bias.data.zero_()

    def forward(self, input_ids, csrc_ids, attention_mask, industry_ids):
        # 领域自适应嵌入
        embeddings = self.domain_embedding(input_ids, csrc_ids)

        # BERT编码
        bert_output = self.bert(
            inputs_embeds=embeddings,
            attention_mask=attention_mask
        ).last_hidden_state

        # 维度转换 (batch, seq_len, hidden) -> (batch, hidden, seq_len)
        cnn_input = bert_output.permute(0, 2, 1)

        # CNN特征提取
        cnn_features = self.cnn(cnn_input)

        # 特征融合
        fused_features = self.feature_fusion(bert_output, cnn_features.permute(0, 2, 1))

        # 行业校准
        calibrated_features = self.industry_calibration(fused_features.mean(dim=1), industry_ids)

        # 风险预测
        risk_prob = self.risk_predictor(calibrated_features)

        # 文本属性预测
        fog_index = self.text_attr_predictor['fog'](calibrated_features)
        ambig_score = self.text_attr_predictor['ambig'](calibrated_features)

        return {
            'risk_prob': risk_prob,
            'fog_index': fog_index,
            'ambig_score': ambig_score,
            'industry_weights': self.industry_calibration.calibration_net[2].weight
        }


class ModelConfig:
    def __init__(self):
        self.base_vocab_size = 21128  # 中文BERT基础词表大小
        self.csrc_dict_size = 1572  # CSRC风险词典大小
        self.num_industries = 13  # 证监会行业分类数量
        self.hidden_size = 768
        self.num_hidden_layers = 6
        self.num_attention_heads = 12
        self.intermediate_size = 3072
        self.hidden_act = 'gelu'
        self.hidden_dropout_prob = 0.1
        self.attention_probs_dropout_prob = 0.1
        self.max_position_embeddings = 512
        self.type_vocab_size = 2
        self.initializer_range = 0.02
        self.cnn_channels = 256
        self.classifier_dropout = 0.2


# 初始化配置
config = ModelConfig()

# 实例化完整模型
model = BERT_CNN_Hybrid(config)

# 打印模型结构
print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
print("关键组件:")
print(f"- 领域自适应嵌入层: {model.domain_embedding}")
print(f"- BERT编码器: {model.bert}")
print(f"- 多尺度CNN: {model.cnn}")
print(f"- 分层特征融合: {model.feature_fusion}")
print(f"- 行业异质性校准: {model.industry_calibration}")
print(f"- 风险预测器: {model.risk_predictor}")
print(f"- 文本属性预测器: {model.text_attr_predictor}")
