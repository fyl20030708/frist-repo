import torch
import torch.nn as nn
import functools
from monai.networks.nets import UNet

def add_conv_stage(dim_in, dim_out, kernel_size=3, stride=1, padding=1, bias=True, useBN=False):
  if useBN:
    return nn.Sequential(
      nn.Conv2d(dim_in, dim_out, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias),
      nn.BatchNorm2d(dim_out),
      nn.LeakyReLU(0.1),
      nn.Conv2d(dim_out, dim_out, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias),
      nn.BatchNorm2d(dim_out),
      nn.LeakyReLU(0.1)
    )
  else:
    return nn.Sequential(
      nn.Conv2d(dim_in, dim_out, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias),
      nn.ReLU(),
      nn.Conv2d(dim_out, dim_out, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias),
      nn.ReLU()
    )

def upsample(ch_coarse, ch_fine):
  return nn.Sequential(
    nn.ConvTranspose2d(ch_coarse, ch_fine, 4, 2, 1, bias=False),
    nn.ReLU()
  )

def get_model(name, dim, features, dropout, norm):
    if name == 'unet':
        return UNet(
            spatial_dims=dim,
            in_channels=1,
            out_channels=1,
            channels=features,
            strides=(2,) * (len(features)-1),
            kernel_size=3,
            up_kernel_size=3,
            num_res_units=2,
            norm=norm,
            dropout=dropout,
        )
    elif name == 'parm':
        return Unet_parm(useBN=True)
    elif name == 'parm_inverse':
        return Unet_parm_inverse(useBN=True)
    elif name == 'parm_multi':
        return Unet_parm_multi(useBN=True)
    elif name == 'parm_multi_single':
        return Unet_parm_multi_single(useBN=True)
    elif name == 'parm_multi_mlp1':
        return Unet_parm_multi_mlp1(useBN=True)
    elif name == 'unet1':
        return UNet1(useBN=True)
    elif name == 'noparm':
        return Unet_noparm(useBN=True)
    elif name == 'parmIR':
        return Unet_parmIR(useBN=True)
    elif name == 'parmv2':
        return Unet_parmv2(useBN=True)
    elif name == 'noparmv2':
        return Unet_noparmv2(useBN=True)
    elif name == 'parmv2_BN':
        return Unet_parmv2_BN(useBN=True)
    elif name == 'parmv2_BN1':
        return Unet_parmv2_BN1(useBN=True)
    elif name == 'parmv2_tse':
        return Unet_parmv2_tse(useBN=True)
    elif name == 'parmv3':
        return Unet_parmv3(useBN=True)
    elif name == "noFlair":
        return Unet_parmv2_noFlair(useBN=True)
    else:
        raise NotImplementedError(f"not support model {name}")

#embedding parm
class EmbeddingLayer(nn.Module):
    def __init__(self, embedding_size):
        super(EmbeddingLayer, self).__init__()
        self.embedding_size = embedding_size
        self.fc_te = nn.Linear(1, embedding_size//2)  # 将 TE 参数映射到嵌入空间
        self.fc_tr = nn.Linear(1, embedding_size//2)
        self.bn_te = nn.LayerNorm(embedding_size//2)
        self.bn_tr = nn.LayerNorm(embedding_size//2)
    def forward(self, te, tr):
        embedded_te = self.fc_te(te.unsqueeze(1)) # 增加一维以匹配线性层的输入要求
        embedded_tr = self.fc_tr(tr.unsqueeze(1))  # 增加一维以匹配线性层的输入要求
        embedded_te = self.bn_te(embedded_te)
        embedded_tr = self.bn_tr(embedded_tr)
        embedded = torch.cat((embedded_te, embedded_tr), dim=1)
        return embedded
class EmbeddingLayer_IR(nn.Module):
    def __init__(self, embedding_size):
        super(EmbeddingLayer_IR, self).__init__()
        self.fc_te = nn.Linear(1, embedding_size//3)  # 将 TE 参数映射到嵌入空间
        self.fc_tr = nn.Linear(1, embedding_size//3)  # 将 TR 参数映射到嵌入空间
        self.fc_ir = nn.Linear(1, embedding_size//3)
        self.bn_te = nn.LayerNorm(embedding_size//3)
        self.bn_tr = nn.LayerNorm(embedding_size//3)
        self.bn_ir = nn.LayerNorm(embedding_size//3)

    def forward(self, te, tr, ir):
        embedded_te = self.fc_te(te.unsqueeze(1))  # 增加一维以匹配线性层的输入要求
        embedded_tr = self.fc_tr(tr.unsqueeze(1))  # 增加一维以匹配线性层的输入要求
        embedded_ir = self.fc_ir(ir.unsqueeze(1))
        embedded_te = self.bn_te(embedded_te)
        embedded_tr = self.bn_tr(embedded_tr)
        embedded_ir = self.bn_ir(embedded_ir)
        embedded = torch.cat((embedded_te, embedded_tr, embedded_ir), dim=1)
        return embedded
class EmbeddingLayer_BN(nn.Module):
    def __init__(self, embedding_size):
        super(EmbeddingLayer_BN, self).__init__()
        self.embedding_size = embedding_size
        self.fc_te = nn.Linear(1, embedding_size//2)  # 将 TE 参数映射到嵌入空间
        self.fc_tr = nn.Linear(1, embedding_size//2)
        self.bn_te = nn.BatchNorm1d(embedding_size//2)
        self.bn_tr = nn.BatchNorm1d(embedding_size//2)
    def forward(self, te, tr):
        embedded_te = self.fc_te(te.unsqueeze(1)) # 增加一维以匹配线性层的输入要求
        embedded_tr = self.fc_tr(tr.unsqueeze(1))  # 增加一维以匹配线性层的输入要求
        embedded_te = self.bn_te(embedded_te)
        embedded_tr = self.bn_tr(embedded_tr)
        embedded = torch.cat((embedded_te, embedded_tr), dim=1)
        return embedded
class EmbeddingLayer_IR_BN(nn.Module):
    def __init__(self, embedding_size):
        super(EmbeddingLayer_IR_BN, self).__init__()
        self.fc_te = nn.Linear(1, embedding_size//3)  # 将 TE 参数映射到嵌入空间
        self.fc_tr = nn.Linear(1, embedding_size//3)  # 将 TR 参数映射到嵌入空间
        self.fc_ir = nn.Linear(1, embedding_size//3)
        self.bn_te = nn.BatchNorm1d(embedding_size//3)
        self.bn_tr = nn.BatchNorm1d(embedding_size//3)
        self.bn_ir = nn.BatchNorm1d(embedding_size//3)

    def forward(self, te, tr, ir):
        embedded_te = self.fc_te(te.unsqueeze(1))  # 增加一维以匹配线性层的输入要求
        embedded_tr = self.fc_tr(tr.unsqueeze(1))  # 增加一维以匹配线性层的输入要求
        embedded_ir = self.fc_ir(ir.unsqueeze(1))
        embedded_te = self.bn_te(embedded_te)
        embedded_tr = self.bn_tr(embedded_tr)
        embedded_ir = self.bn_ir(embedded_ir)
        embedded = torch.cat((embedded_te, embedded_tr, embedded_ir), dim=1)
        return embedded
class EmbeddingLayer_BN1(nn.Module):
    def __init__(self, embedding_size):
        super(EmbeddingLayer_BN1, self).__init__()
        self.embedding_size = embedding_size
        # 定义卷积层以将参数编码为二维矩阵
        self.fc_te = nn.Linear(1, embedding_size * embedding_size)
        self.fc_tr = nn.Linear(1, embedding_size * embedding_size)
        self.bn_te = nn.BatchNorm2d(1)
        self.bn_tr = nn.BatchNorm2d(1)

    def forward(self, te, tr):
        # 将参数调整为 (batchsize, 1, 1, 1) 以适配卷积层
        te = te.view(-1, 1)
        tr = tr.view(-1, 1)
        embedded_te = self.fc_te(te)  # 输出形状 (batch_size, embedding_size * embedding_size)
        embedded_tr = self.fc_tr(tr)
        embedded_te = embedded_te.view(-1, 1, self.embedding_size, self.embedding_size)
        embedded_tr = embedded_tr.view(-1, 1, self.embedding_size, self.embedding_size)
        embedded_te = self.bn_te(embedded_te)
        embedded_tr = self.bn_tr(embedded_tr)
        embedded = torch.cat((embedded_te, embedded_tr), dim=1)  # 维度拼接，输出形状 (batchsize, 2, embedding_size, embedding_size)
        return embedded
class EmbeddingLayer_IR_BN1(nn.Module):
    def __init__(self, embedding_size):
        super(EmbeddingLayer_IR_BN1, self).__init__()
        self.embedding_size = embedding_size
        # 定义卷积层以将参数编码为二维矩阵
        self.fc_te = nn.Linear(1, embedding_size * embedding_size)
        self.fc_tr = nn.Linear(1, embedding_size * embedding_size)
        self.fc_ir = nn.Linear(1, embedding_size * embedding_size)
        self.bn_te = nn.BatchNorm2d(1)
        self.bn_tr = nn.BatchNorm2d(1)
        self.bn_ir = nn.BatchNorm2d(1)

    def forward(self, te, tr, ir):
        te = te.view(-1, 1)
        tr = tr.view(-1, 1)
        ir = ir.view(-1, 1)
        embedded_te = self.fc_te(te)  
        embedded_tr = self.fc_tr(tr)
        embedded_ir = self.fc_tr(ir)
        embedded_te = embedded_te.view(-1, 1, self.embedding_size, self.embedding_size)
        embedded_tr = embedded_tr.view(-1, 1, self.embedding_size, self.embedding_size)
        embedded_ir = embedded_ir.view(-1, 1, self.embedding_size, self.embedding_size)
        embedded_te = self.bn_te(embedded_te)
        embedded_tr = self.bn_tr(embedded_tr)
        embedded_ir = self.bn_ir(embedded_ir)
        embedded = torch.cat((embedded_te, embedded_tr, embedded_ir), dim=1)  

        return embedded
class Unet_parm(nn.Module):
  '''
  加了参数tetr编码的unet:单输入单输出
  '''
  def __init__(self, useBN=False, embedding_size=8):
    super(Unet_parm, self).__init__()
    self.embedding_layer = EmbeddingLayer_single_te(embedding_size)

    self.conv1   = add_conv_stage(1, 32, useBN=useBN)
    self.conv2   = add_conv_stage(32, 64, useBN=useBN)
    self.conv3   = add_conv_stage(64, 128, useBN=useBN)
    self.conv4   = add_conv_stage(128, 256, useBN=useBN)
    self.conv5   = add_conv_stage(256, 512, useBN=useBN)
    
    self.mlp_conv1 = add_conv_stage(512 + embedding_size, 512, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    self.conv4m = add_conv_stage(512, 256, useBN=useBN)
    self.conv3m = add_conv_stage(256, 128, useBN=useBN)
    self.conv2m = add_conv_stage(128,  64, useBN=useBN)
    self.conv1m = add_conv_stage(64,  32, useBN=useBN)
    
    self.conv0  = nn.Conv2d(32, 1, 3, 1, 1)
     
    #1*1卷积将图像和参数特征图融合
    
    self.conv = add_conv_stage(520, 16, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    # self.mlp_conv1 = add_conv_stage(512+embedding_size, 32, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    # self.mlp_conv2 = add_conv_stage(32, 32, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    # self.mlp_conv3 = add_conv_stage(32, 16, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    self.max_pool = nn.MaxPool2d(2)

    self.upsample54 = upsample(512, 256)
    self.upsample43 = upsample(256, 128)
    self.upsample32 = upsample(128, 64)
    self.upsample21 = upsample(64, 32)

    ## weight initialization
    for m in self.modules():
      if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
        if m.bias is not None:
          m.bias.data.zero_()


  def forward(self, x, te):
    em = self.embedding_layer(te)   #对TE和TR编码成（batch，embedding_size=16）的向量（nn.liner）
    conv1_out = self.conv1(x)
    conv2_out = self.conv2(self.max_pool(conv1_out))
    conv3_out = self.conv3(self.max_pool(conv2_out))
    conv4_out = self.conv4(self.max_pool(conv3_out))
    conv5_out = self.conv5(self.max_pool(conv4_out))    #[batch, 512, 16, 16]
    #将参数编码和图像编码concat到一起
    em0 = em.unsqueeze(-1).unsqueeze(-1)  # [batch, embedding_size=16, 1, 1]
    em = em0.expand(-1, -1, conv5_out.shape[2], conv5_out.shape[3])  # [batch, embedding_size=16, 16, 16]
    add_em = torch.cat((em, conv5_out), dim = 1)       #[batch, 512+16, 16, 16]   
    # 对连接后的特征图进行卷积
    
    out_feature = self.mlp_conv1(add_em)    #1*1的卷积：self.conv = add_conv_stage(528, 16, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    # mlp_feature = self.mlp_conv1(add_em)
    # mlp_feature = self.mlp_conv2(mlp_feature)
    # out_feature = self.mlp_conv3(mlp_feature)

    conv5m_out = torch.cat((self.upsample54(out_feature), conv4_out), 1)
    conv4m_out = self.conv4m(conv5m_out)

    conv4m_out_ = torch.cat((self.upsample43(conv4m_out), conv3_out), 1)
    conv3m_out = self.conv3m(conv4m_out_)

    conv3m_out_ = torch.cat((self.upsample32(conv3m_out), conv2_out), 1)
    conv2m_out = self.conv2m(conv3m_out_)

    conv2m_out_ = torch.cat((self.upsample21(conv2m_out), conv1_out), 1)
    conv1m_out = self.conv1m(conv2m_out_)

    conv0_out = self.conv0(conv1m_out)
    return conv0_out
  
class Unet_parm_inverse(nn.Module):
  '''
  反向测试 输入T1W、T2W和T2flair以及同一个TETR,输出T1map
  '''
  def __init__(self, useBN=False, embedding_size=8):
    super(Unet_parm, self).__init__()
    self.embedding_layer = EmbeddingLayer(embedding_size)
    self.conv1   = add_conv_stage(3, 32, useBN=useBN)
    self.conv2   = add_conv_stage(32, 64, useBN=useBN)
    self.conv3   = add_conv_stage(64, 128, useBN=useBN)
    self.conv4   = add_conv_stage(128, 256, useBN=useBN)
    self.conv5   = add_conv_stage(256, 512, useBN=useBN)

    self.conv4m = add_conv_stage(512, 256, useBN=useBN)
    self.conv3m = add_conv_stage(256, 128, useBN=useBN)
    self.conv2m = add_conv_stage(128,  64, useBN=useBN)
    self.conv1m = add_conv_stage(64,  32, useBN=useBN)
    
    self.conv0  = nn.Conv2d(32, 1, 3, 1, 1)
     
    #1*1卷积将图像和参数特征图融合
    
    self.conv = add_conv_stage(520, 16, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    self.mlp_conv1 = add_conv_stage(512+embedding_size, 32, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    self.mlp_conv2 = add_conv_stage(32, 32, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    self.mlp_conv3 = add_conv_stage(32, 16, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    self.max_pool = nn.MaxPool2d(2)

    self.upsample54 = upsample(512+16, 256)
    self.upsample43 = upsample(256, 128)
    self.upsample32 = upsample(128, 64)
    self.upsample21 = upsample(64, 32)

    ## weight initialization
    for m in self.modules():
      if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
        if m.bias is not None:
          m.bias.data.zero_()


  def forward(self, x_t1m, x_t2m, x_pdm, te, tr):
    em = self.embedding_layer(te, tr)   #对TE和TR编码成（batch，embedding_size=16）的向量（nn.liner）
    # Concatenate the three input images along the channel dimension
    x = torch.cat((x_t1m, x_t2m, x_pdm), dim=1)
    conv1_out = self.conv1(x)
    conv2_out = self.conv2(self.max_pool(conv1_out))
    conv3_out = self.conv3(self.max_pool(conv2_out))
    conv4_out = self.conv4(self.max_pool(conv3_out))
    conv5_out = self.conv5(self.max_pool(conv4_out))    #[batch, 512, 16, 16]
    #将参数编码和图像编码concat到一起
    em0 = em.unsqueeze(-1).unsqueeze(-1)  # [batch, embedding_size=16, 1, 1]
    em = em0.expand(-1, -1, conv5_out.shape[2], conv5_out.shape[3])  # [batch, embedding_size=16, 16, 16]
    add_em = torch.cat((em, conv5_out), dim = 1)       #[batch, 512+16, 16, 16]   
    # 对连接后的特征图进行卷积
    
    out_feature = self.conv(add_em)    #1*1的卷积：self.conv = add_conv_stage(528, 16, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    mlp_feature = self.mlp_conv1(add_em)
    mlp_feature = self.mlp_conv2(mlp_feature)
    out_feature = self.mlp_conv3(mlp_feature)
    out_features = torch.cat((conv5_out, out_feature), dim=1)   # 再和原来的图像特征图concat 512+16=528  

    conv5m_out = torch.cat((self.upsample54(out_features), conv4_out), 1)
    conv4m_out = self.conv4m(conv5m_out)

    conv4m_out_ = torch.cat((self.upsample43(conv4m_out), conv3_out), 1)
    conv3m_out = self.conv3m(conv4m_out_)

    conv3m_out_ = torch.cat((self.upsample32(conv3m_out), conv2_out), 1)
    conv2m_out = self.conv2m(conv3m_out_)

    conv2m_out_ = torch.cat((self.upsample21(conv2m_out), conv1_out), 1)
    conv1m_out = self.conv1m(conv2m_out_)

    conv0_out = self.conv0(conv1m_out)

    return conv0_out
class Unet_parm_multi(nn.Module):
  '''
  加了参数tetr编码的unet
  多输入多输出
  '''
  def __init__(self, useBN=False, embedding_size=8):
    super(Unet_parm_multi, self).__init__()
    self.embedding_layer_t1w = EmbeddingLayer(embedding_size)
    self.embedding_layer_t2w = EmbeddingLayer(embedding_size)
    self.embedding_layer_t2flair = EmbeddingLayer(embedding_size)
    # T1W branch
    self.conv1_t1w = add_conv_stage(1, 32, useBN=useBN)
    self.conv2_t1w = add_conv_stage(32, 64, useBN=useBN)
    self.conv3_t1w = add_conv_stage(64, 128, useBN=useBN)
    self.conv4_t1w = add_conv_stage(128, 256, useBN=useBN)
    self.conv5_t1w = add_conv_stage(256, 256, useBN=useBN)
    # T2W branch
    self.conv1_t2w = add_conv_stage(1, 32, useBN=useBN)
    self.conv2_t2w = add_conv_stage(32, 64, useBN=useBN)
    self.conv3_t2w = add_conv_stage(64, 128, useBN=useBN)
    self.conv4_t2w = add_conv_stage(128, 256, useBN=useBN)
    self.conv5_t2w = add_conv_stage(256, 256, useBN=useBN)
    # T2FLAIR branch
    self.conv1_t2flair = add_conv_stage(1, 32, useBN=useBN)
    self.conv2_t2flair = add_conv_stage(32, 64, useBN=useBN)
    self.conv3_t2flair = add_conv_stage(64, 128, useBN=useBN)
    self.conv4_t2flair = add_conv_stage(128, 256, useBN=useBN)
    self.conv5_t2flair = add_conv_stage(256, 256, useBN=useBN)

    self.conv = add_conv_stage(64*3, 64*3, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)

    self.conv4m = add_conv_stage(256*4, 256, useBN=useBN)
    self.conv3m = add_conv_stage(128*4, 128, useBN=useBN)
    self.conv2m = add_conv_stage(64*4, 64, useBN=useBN)
    self.conv1m = add_conv_stage(32*4, 32, useBN=useBN)

    self.conv0 = nn.Conv2d(32, 1, 3, 1, 1)
     # 单输出改为多输出
    self.conv0_t1map = nn.Conv2d(32, 1, 3, 1, 1)
    self.conv0_t2map = nn.Conv2d(32, 1, 3, 1, 1)
    self.conv0_pdmap = nn.Conv2d(32, 1, 3, 1, 1)
#1*1卷积将图像和参数特征图融合
    self.mlp_conv1_t1w = add_conv_stage(256+embedding_size, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    self.mlp_conv2_t1w = add_conv_stage(128, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    self.mlp_conv1_t2w = add_conv_stage(256+embedding_size, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    self.mlp_conv2_t2w = add_conv_stage(128, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)  
    self.mlp_conv1_t2flair = add_conv_stage(256 + embedding_size, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    self.mlp_conv2_t2flair = add_conv_stage(128, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    self.max_pool = nn.MaxPool2d(2)
    self.upsample54 = upsample(64*3, 256)
    self.upsample43 = upsample(256, 128)
    self.upsample32 = upsample(128, 64)
    self.upsample21 = upsample(64, 32)

    # Weight initialization
    for m in self.modules():
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
            if m.bias is not None:
                m.bias.data.zero_()

  def forward(self, x_t1w, x_t2w, x_t2flair, te_t1w, tr_t1w, te_t2w, tr_t2w, te_t2flair, tr_t2flair):
      # T1W branch
      em_t1w = self.embedding_layer_t1w(te_t1w, tr_t1w)
      conv1_out_t1w = self.conv1_t1w(x_t1w)
      conv2_out_t1w = self.conv2_t1w(self.max_pool(conv1_out_t1w))
      conv3_out_t1w = self.conv3_t1w(self.max_pool(conv2_out_t1w))
      conv4_out_t1w = self.conv4_t1w(self.max_pool(conv3_out_t1w))
      conv5_out_t1w = self.conv5_t1w(self.max_pool(conv4_out_t1w))
      em0_t1w = em_t1w.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv5_out_t1w.shape[2], conv5_out_t1w.shape[3])
      add_em_t1w = torch.cat((em0_t1w, conv5_out_t1w), dim=1)   #8+256=264
      mlp_feature_t1w = self.mlp_conv1_t1w(add_em_t1w)   #128
      out_feature_t1w = self.mlp_conv2_t2w(mlp_feature_t1w)  #64
      # T2W branch
      em_t2w = self.embedding_layer_t2w(te_t2w, tr_t2w)
      conv1_out_t2w = self.conv1_t2w(x_t2w)
      conv2_out_t2w = self.conv2_t2w(self.max_pool(conv1_out_t2w))
      conv3_out_t2w = self.conv3_t2w(self.max_pool(conv2_out_t2w))
      conv4_out_t2w = self.conv4_t2w(self.max_pool(conv3_out_t2w))
      conv5_out_t2w = self.conv5_t2w(self.max_pool(conv4_out_t2w))
      em0_t2w = em_t2w.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv5_out_t2w.shape[2], conv5_out_t2w.shape[3])
      add_em_t2w = torch.cat((em0_t2w, conv5_out_t2w), dim=1)
      mlp_feature_t2w = self.mlp_conv1_t2w(add_em_t2w)
      out_feature_t2w = self.mlp_conv2_t2w(mlp_feature_t2w)
      # T2FLAIR branch
      em_t2flair = self.embedding_layer_t2flair(te_t2flair, tr_t2flair)
      conv1_out_t2flair = self.conv1_t2flair(x_t2flair)
      conv2_out_t2flair = self.conv2_t2flair(self.max_pool(conv1_out_t2flair))
      conv3_out_t2flair = self.conv3_t2flair(self.max_pool(conv2_out_t2flair))
      conv4_out_t2flair = self.conv4_t2flair(self.max_pool(conv3_out_t2flair))
      conv5_out_t2flair = self.conv5_t2flair(self.max_pool(conv4_out_t2flair))
      em0_t2flair = em_t2flair.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv5_out_t2flair.shape[2], conv5_out_t2flair.shape[3])
      add_em_t2flair = torch.cat((em0_t2flair, conv5_out_t2flair), dim=1)
      mlp_feature_t2flair = self.mlp_conv1_t2flair(add_em_t2flair)
      out_feature_t2flair = self.mlp_conv2_t2flair(mlp_feature_t2flair)
      # Concatenate features from all branches
      combined_features = torch.cat((out_feature_t1w, out_feature_t2w, out_feature_t2flair), dim=1) #128*3
      out_feature = self.conv(combined_features)  #融合后的特征图维度128*3

      conv5m_out = torch.cat((self.upsample54(out_feature), conv4_out_t1w, conv4_out_t2w, conv4_out_t2flair), 1) #256*4=1024
      conv4m_out = self.conv4m(conv5m_out)  #256

      conv4m_out_ = torch.cat((self.upsample43(conv4m_out), conv3_out_t1w, conv3_out_t2w, conv3_out_t2flair), 1)#128*4
      conv3m_out = self.conv3m(conv4m_out_)#128

      conv3m_out_ = torch.cat((self.upsample32(conv3m_out), conv2_out_t1w, conv2_out_t2w, conv2_out_t2flair), 1)#64*4
      conv2m_out = self.conv2m(conv3m_out_)#64

      conv2m_out_ = torch.cat((self.upsample21(conv2m_out), conv1_out_t1w, conv1_out_t2w, conv1_out_t2flair), 1)#32*4
      conv1m_out = self.conv1m(conv2m_out_)#32

      # conv0_out = self.conv0(conv1m_out)
      # 分别获取三个输出
      conv0_t1map_out = self.conv0_t1map(conv1m_out)
      conv0_t2map_out = self.conv0_t2map(conv1m_out)
      conv0_pdmap_out = self.conv0_pdmap(conv1m_out)
      return conv0_t1map_out, conv0_t2map_out, conv0_pdmap_out
class Unet_parm_multi_single(nn.Module):
  '''
  加了参数tetr编码的unet
  多输入单输出
  '''
  def __init__(self, useBN=False, embedding_size=8):
    super(Unet_parm_multi_single, self).__init__()
    self.embedding_layer_t1w = EmbeddingLayer(embedding_size)
    self.embedding_layer_t2w = EmbeddingLayer(embedding_size)
    self.embedding_layer_t2flair = EmbeddingLayer(embedding_size)
    # T1W branch
    self.conv1_t1w = add_conv_stage(1, 32, useBN=useBN)
    self.conv2_t1w = add_conv_stage(32, 64, useBN=useBN)
    self.conv3_t1w = add_conv_stage(64, 128, useBN=useBN)
    self.conv4_t1w = add_conv_stage(128, 256, useBN=useBN)
    self.conv5_t1w = add_conv_stage(256, 256, useBN=useBN)
    # T2W branch
    self.conv1_t2w = add_conv_stage(1, 32, useBN=useBN)
    self.conv2_t2w = add_conv_stage(32, 64, useBN=useBN)
    self.conv3_t2w = add_conv_stage(64, 128, useBN=useBN)
    self.conv4_t2w = add_conv_stage(128, 256, useBN=useBN)
    self.conv5_t2w = add_conv_stage(256, 256, useBN=useBN)
    # T2FLAIR branch
    self.conv1_t2flair = add_conv_stage(1, 32, useBN=useBN)
    self.conv2_t2flair = add_conv_stage(32, 64, useBN=useBN)
    self.conv3_t2flair = add_conv_stage(64, 128, useBN=useBN)
    self.conv4_t2flair = add_conv_stage(128, 256, useBN=useBN)
    self.conv5_t2flair = add_conv_stage(256, 256, useBN=useBN)

    self.conv = add_conv_stage(64*3, 64*3, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)

    self.conv4m = add_conv_stage(256*4, 256, useBN=useBN)
    self.conv3m = add_conv_stage(128*4, 128, useBN=useBN)
    self.conv2m = add_conv_stage(64*4, 64, useBN=useBN)
    self.conv1m = add_conv_stage(32*4, 32, useBN=useBN)

    self.conv0 = nn.Conv2d(32, 1, 3, 1, 1)
#1*1卷积将图像和参数特征图融合
    self.mlp_conv1_t1w = add_conv_stage(256+embedding_size, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    self.mlp_conv2_t1w = add_conv_stage(128, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    self.mlp_conv1_t2w = add_conv_stage(256+embedding_size, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    self.mlp_conv2_t2w = add_conv_stage(128, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)  
    self.mlp_conv1_t2flair = add_conv_stage(256 + embedding_size, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    self.mlp_conv2_t2flair = add_conv_stage(128, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    self.max_pool = nn.MaxPool2d(2)
    self.upsample54 = upsample(64*3, 256)
    self.upsample43 = upsample(256, 128)
    self.upsample32 = upsample(128, 64)
    self.upsample21 = upsample(64, 32)

    # Weight initialization
    for m in self.modules():
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
            if m.bias is not None:
                m.bias.data.zero_()

  def forward(self, x_t1w, x_t2w, x_t2flair, te_t1w, tr_t1w, te_t2w, tr_t2w, te_t2flair, tr_t2flair):
      # T1W branch
      em_t1w = self.embedding_layer_t1w(te_t1w, tr_t1w)
      conv1_out_t1w = self.conv1_t1w(x_t1w)
      conv2_out_t1w = self.conv2_t1w(self.max_pool(conv1_out_t1w))
      conv3_out_t1w = self.conv3_t1w(self.max_pool(conv2_out_t1w))
      conv4_out_t1w = self.conv4_t1w(self.max_pool(conv3_out_t1w))
      conv5_out_t1w = self.conv5_t1w(self.max_pool(conv4_out_t1w))
      em0_t1w = em_t1w.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv5_out_t1w.shape[2], conv5_out_t1w.shape[3])
      add_em_t1w = torch.cat((em0_t1w, conv5_out_t1w), dim=1)
      mlp_feature_t1w = self.mlp_conv1_t1w(add_em_t1w)
      out_feature_t1w = self.mlp_conv2_t2w(mlp_feature_t1w)
      # T2W branch
      em_t2w = self.embedding_layer_t2w(te_t2w, tr_t2w)
      conv1_out_t2w = self.conv1_t2w(x_t2w)
      conv2_out_t2w = self.conv2_t2w(self.max_pool(conv1_out_t2w))
      conv3_out_t2w = self.conv3_t2w(self.max_pool(conv2_out_t2w))
      conv4_out_t2w = self.conv4_t2w(self.max_pool(conv3_out_t2w))
      conv5_out_t2w = self.conv5_t2w(self.max_pool(conv4_out_t2w))
      em0_t2w = em_t2w.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv5_out_t2w.shape[2], conv5_out_t2w.shape[3])
      add_em_t2w = torch.cat((em0_t2w, conv5_out_t2w), dim=1)
      mlp_feature_t2w = self.mlp_conv1_t2w(add_em_t2w)
      out_feature_t2w = self.mlp_conv2_t2w(mlp_feature_t2w)
      # T2FLAIR branch
      em_t2flair = self.embedding_layer_t2flair(te_t2flair, tr_t2flair)
      conv1_out_t2flair = self.conv1_t2flair(x_t2flair)
      conv2_out_t2flair = self.conv2_t2flair(self.max_pool(conv1_out_t2flair))
      conv3_out_t2flair = self.conv3_t2flair(self.max_pool(conv2_out_t2flair))
      conv4_out_t2flair = self.conv4_t2flair(self.max_pool(conv3_out_t2flair))
      conv5_out_t2flair = self.conv5_t2flair(self.max_pool(conv4_out_t2flair))
      em0_t2flair = em_t2flair.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv5_out_t2flair.shape[2], conv5_out_t2flair.shape[3])
      add_em_t2flair = torch.cat((em0_t2flair, conv5_out_t2flair), dim=1)
      mlp_feature_t2flair = self.mlp_conv1_t2flair(add_em_t2flair)
      out_feature_t2flair = self.mlp_conv2_t2flair(mlp_feature_t2flair)
      # Concatenate features from all branches
      combined_features = torch.cat((out_feature_t1w, out_feature_t2w, out_feature_t2flair), dim=1) #64*3
      out_feature = self.conv(combined_features)  #融合后的特征图维度64*3

      conv5m_out = torch.cat((self.upsample54(out_feature), conv4_out_t1w, conv4_out_t2w, conv4_out_t2flair), 1) #256*4=1024
      conv4m_out = self.conv4m(conv5m_out)  #256

      conv4m_out_ = torch.cat((self.upsample43(conv4m_out), conv3_out_t1w, conv3_out_t2w, conv3_out_t2flair), 1)#128*4
      conv3m_out = self.conv3m(conv4m_out_)#128

      conv3m_out_ = torch.cat((self.upsample32(conv3m_out), conv2_out_t1w, conv2_out_t2w, conv2_out_t2flair), 1)#64*4
      conv2m_out = self.conv2m(conv3m_out_)#64

      conv2m_out_ = torch.cat((self.upsample21(conv2m_out), conv1_out_t1w, conv1_out_t2w, conv1_out_t2flair), 1)#32*4
      conv1m_out = self.conv1m(conv2m_out_)#32

      conv0_out = self.conv0(conv1m_out)
      return conv0_out
class Unet_parm_multi_mlp1(nn.Module):
  '''
  加了参数tetr编码的unet
  多输入多输出
  '''
  def __init__(self, useBN=False, embedding_size=8):
    super(Unet_parm_multi_mlp1, self).__init__()
    self.embedding_layer_t1w = EmbeddingLayer(embedding_size)
    self.embedding_layer_t2w = EmbeddingLayer(embedding_size)
    self.embedding_layer_t2flair = EmbeddingLayer(embedding_size)
    # T1W branch
    self.conv1_t1w = add_conv_stage(1, 32, useBN=useBN)
    self.conv2_t1w = add_conv_stage(32, 64, useBN=useBN)
    self.conv3_t1w = add_conv_stage(64, 128, useBN=useBN)
    self.conv4_t1w = add_conv_stage(128, 256, useBN=useBN)
    self.conv5_t1w = add_conv_stage(256, 256, useBN=useBN)
    # T2W branch
    self.conv1_t2w = add_conv_stage(1, 32, useBN=useBN)
    self.conv2_t2w = add_conv_stage(32, 64, useBN=useBN)
    self.conv3_t2w = add_conv_stage(64, 128, useBN=useBN)
    self.conv4_t2w = add_conv_stage(128, 256, useBN=useBN)
    self.conv5_t2w = add_conv_stage(256, 256, useBN=useBN)
    # T2FLAIR branch
    self.conv1_t2flair = add_conv_stage(1, 32, useBN=useBN)
    self.conv2_t2flair = add_conv_stage(32, 64, useBN=useBN)
    self.conv3_t2flair = add_conv_stage(64, 128, useBN=useBN)
    self.conv4_t2flair = add_conv_stage(128, 256, useBN=useBN)
    self.conv5_t2flair = add_conv_stage(256, 256, useBN=useBN)

    self.conv = add_conv_stage(128*3, 128*3, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)

    self.conv4m = add_conv_stage(256*4, 256, useBN=useBN)
    self.conv3m = add_conv_stage(128*4, 128, useBN=useBN)
    self.conv2m = add_conv_stage(64*4, 64, useBN=useBN)
    self.conv1m = add_conv_stage(32*4, 32, useBN=useBN)

    self.conv0 = nn.Conv2d(32, 1, 3, 1, 1)
     # 单输出改为多输出
    self.conv0_t1map = nn.Conv2d(32, 1, 3, 1, 1)
    self.conv0_t2map = nn.Conv2d(32, 1, 3, 1, 1)
    self.conv0_pdmap = nn.Conv2d(32, 1, 3, 1, 1)
#1*1卷积将图像和参数特征图融合
    self.mlp_conv1_t1w = add_conv_stage(256+embedding_size, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    # self.mlp_conv2_t1w = add_conv_stage(128, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    self.mlp_conv1_t2w = add_conv_stage(256+embedding_size, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    # self.mlp_conv2_t2w = add_conv_stage(128, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)  
    self.mlp_conv1_t2flair = add_conv_stage(256 + embedding_size, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    # self.mlp_conv2_t2flair = add_conv_stage(128, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    self.max_pool = nn.MaxPool2d(2)
    self.upsample54 = upsample(128*3, 256)
    self.upsample43 = upsample(256, 128)
    self.upsample32 = upsample(128, 64)
    self.upsample21 = upsample(64, 32)

    # Weight initialization
    for m in self.modules():
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
            if m.bias is not None:
                m.bias.data.zero_()

  def forward(self, x_t1w, x_t2w, x_t2flair, te_t1w, tr_t1w, te_t2w, tr_t2w, te_t2flair, tr_t2flair):
      # T1W branch
      em_t1w = self.embedding_layer_t1w(te_t1w, tr_t1w)
      conv1_out_t1w = self.conv1_t1w(x_t1w)
      conv2_out_t1w = self.conv2_t1w(self.max_pool(conv1_out_t1w))
      conv3_out_t1w = self.conv3_t1w(self.max_pool(conv2_out_t1w))
      conv4_out_t1w = self.conv4_t1w(self.max_pool(conv3_out_t1w))
      conv5_out_t1w = self.conv5_t1w(self.max_pool(conv4_out_t1w))
      em0_t1w = em_t1w.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv5_out_t1w.shape[2], conv5_out_t1w.shape[3])
      add_em_t1w = torch.cat((em0_t1w, conv5_out_t1w), dim=1)   #8+256=264
      mlp_feature_t1w = self.mlp_conv1_t1w(add_em_t1w)   #128
      # out_feature_t1w = self.mlp_conv2_t2w(mlp_feature_t1w)  #64
      # T2W branch
      em_t2w = self.embedding_layer_t2w(te_t2w, tr_t2w)
      conv1_out_t2w = self.conv1_t2w(x_t2w)
      conv2_out_t2w = self.conv2_t2w(self.max_pool(conv1_out_t2w))
      conv3_out_t2w = self.conv3_t2w(self.max_pool(conv2_out_t2w))
      conv4_out_t2w = self.conv4_t2w(self.max_pool(conv3_out_t2w))
      conv5_out_t2w = self.conv5_t2w(self.max_pool(conv4_out_t2w))
      em0_t2w = em_t2w.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv5_out_t2w.shape[2], conv5_out_t2w.shape[3])
      add_em_t2w = torch.cat((em0_t2w, conv5_out_t2w), dim=1)
      mlp_feature_t2w = self.mlp_conv1_t2w(add_em_t2w)
      # out_feature_t2w = self.mlp_conv2_t2w(mlp_feature_t2w)
      # T2FLAIR branch
      em_t2flair = self.embedding_layer_t2flair(te_t2flair, tr_t2flair)
      conv1_out_t2flair = self.conv1_t2flair(x_t2flair)
      conv2_out_t2flair = self.conv2_t2flair(self.max_pool(conv1_out_t2flair))
      conv3_out_t2flair = self.conv3_t2flair(self.max_pool(conv2_out_t2flair))
      conv4_out_t2flair = self.conv4_t2flair(self.max_pool(conv3_out_t2flair))
      conv5_out_t2flair = self.conv5_t2flair(self.max_pool(conv4_out_t2flair))
      em0_t2flair = em_t2flair.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv5_out_t2flair.shape[2], conv5_out_t2flair.shape[3])
      add_em_t2flair = torch.cat((em0_t2flair, conv5_out_t2flair), dim=1)
      mlp_feature_t2flair = self.mlp_conv1_t2flair(add_em_t2flair)
      # out_feature_t2flair = self.mlp_conv2_t2flair(mlp_feature_t2flair)
      # Concatenate features from all branches
      combined_features = torch.cat((mlp_feature_t1w, mlp_feature_t2w, mlp_feature_t2flair), dim=1) #128*3
      out_feature = self.conv(combined_features)  #融合后的特征图维度128*3

      conv5m_out = torch.cat((self.upsample54(out_feature), conv4_out_t1w, conv4_out_t2w, conv4_out_t2flair), 1) #256*4=1024
      conv4m_out = self.conv4m(conv5m_out)  #256

      conv4m_out_ = torch.cat((self.upsample43(conv4m_out), conv3_out_t1w, conv3_out_t2w, conv3_out_t2flair), 1)#128*4
      conv3m_out = self.conv3m(conv4m_out_)#128

      conv3m_out_ = torch.cat((self.upsample32(conv3m_out), conv2_out_t1w, conv2_out_t2w, conv2_out_t2flair), 1)#64*4
      conv2m_out = self.conv2m(conv3m_out_)#64

      conv2m_out_ = torch.cat((self.upsample21(conv2m_out), conv1_out_t1w, conv1_out_t2w, conv1_out_t2flair), 1)#32*4
      conv1m_out = self.conv1m(conv2m_out_)#32

      # conv0_out = self.conv0(conv1m_out)
      # 分别获取三个输出
      conv0_t1map_out = self.conv0_t1map(conv1m_out)
      conv0_t2map_out = self.conv0_t2map(conv1m_out)
      conv0_pdmap_out = self.conv0_pdmap(conv1m_out)
      return conv0_t1map_out, conv0_t2map_out, conv0_pdmap_out
# Defines the generator that consists of Resnet blocks between a few downsampling/upsampling operations.
# Code and idea originally from Justin Johnson's architecture.
# https://github.com/jcjohnson/fast-neural-style/
class Unet_noparmv2(nn.Module):
  '''
  不加参数编码的unet
  多输入多输出
  改了一个加参版本v2的对应不加参版本
  '''
  def __init__(self, useBN=False):
    super(Unet_noparmv2, self).__init__()
    # T1W branch
    self.conv1_t1w = add_conv_stage(1, 32, useBN=useBN)
    self.conv2_t1w = add_conv_stage(32, 64, useBN=useBN)
    self.conv3_t1w = add_conv_stage(64, 128, useBN=useBN)
    self.conv4_t1w = add_conv_stage(128, 256, useBN=useBN)
    # T2W branch
    self.conv1_t2w = add_conv_stage(1, 32, useBN=useBN)
    self.conv2_t2w = add_conv_stage(32, 64, useBN=useBN)
    self.conv3_t2w = add_conv_stage(64, 128, useBN=useBN)
    self.conv4_t2w = add_conv_stage(128, 256, useBN=useBN)
    # T2FLAIR branch
    self.conv1_t2flair = add_conv_stage(1, 32, useBN=useBN)
    self.conv2_t2flair = add_conv_stage(32, 64, useBN=useBN)
    self.conv3_t2flair = add_conv_stage(64, 128, useBN=useBN)
    self.conv4_t2flair = add_conv_stage(128, 256, useBN=useBN)

    self.conv = add_conv_stage(256*3, 256*3, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)

    self.conv4m = add_conv_stage(256+128*3, 256, useBN=useBN)
    self.conv3m = add_conv_stage(128+64*3, 128, useBN=useBN)
    self.conv2m = add_conv_stage(64+32*3, 64, useBN=useBN)

     # 单输出改为多输出
    self.conv0_t1map = nn.Conv2d(64, 1, 3, 1, 1)
    self.conv0_t2map = nn.Conv2d(64, 1, 3, 1, 1)
    self.conv0_pdmap = nn.Conv2d(64, 1, 3, 1, 1)

    self.max_pool = nn.MaxPool2d(2)
    self.upsample54 = upsample(256*3, 256)
    self.upsample43 = upsample(256, 128)
    self.upsample32 = upsample(128, 64)

    # Weight initialization
    for m in self.modules():
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
            if m.bias is not None:
                m.bias.data.zero_()

  def forward(self, x_t1w, x_t2w, x_t2flair):
      # T1W branch
      conv1_out_t1w = self.conv1_t1w(x_t1w)
      conv2_out_t1w = self.conv2_t1w(self.max_pool(conv1_out_t1w))
      conv3_out_t1w = self.conv3_t1w(self.max_pool(conv2_out_t1w))
      conv4_out_t1w = self.conv4_t1w(self.max_pool(conv3_out_t1w))
      # T2W branch
      conv1_out_t2w = self.conv1_t2w(x_t2w)
      conv2_out_t2w = self.conv2_t2w(self.max_pool(conv1_out_t2w))
      conv3_out_t2w = self.conv3_t2w(self.max_pool(conv2_out_t2w))
      conv4_out_t2w = self.conv4_t2w(self.max_pool(conv3_out_t2w))

      # T2FLAIR branch
      conv1_out_t2flair = self.conv1_t2flair(x_t2flair)
      conv2_out_t2flair = self.conv2_t2flair(self.max_pool(conv1_out_t2flair))
      conv3_out_t2flair = self.conv3_t2flair(self.max_pool(conv2_out_t2flair))
      conv4_out_t2flair = self.conv4_t2flair(self.max_pool(conv3_out_t2flair))
      # Concatenate features from all branches
      combined_features = torch.cat((conv4_out_t1w, conv4_out_t2w, conv4_out_t2flair), dim=1) #256*3
    
      conv5m_out = torch.cat((self.upsample54(combined_features), conv3_out_t1w, conv3_out_t2w, conv3_out_t2flair), 1) #256+128*3=
      conv4m_out = self.conv4m(conv5m_out)  #256

      conv4m_out_ = torch.cat((self.upsample43(conv4m_out), conv2_out_t1w, conv2_out_t2w, conv2_out_t2flair), 1)#256+64*3
      conv3m_out = self.conv3m(conv4m_out_)#128

      conv3m_out_ = torch.cat((self.upsample32(conv3m_out), conv1_out_t1w, conv1_out_t2w, conv1_out_t2flair), 1)#64*4
      conv2m_out = self.conv2m(conv3m_out_)#64

      # conv0_out = self.conv0(conv1m_out)
      # 分别获取三个输出
      conv0_t1map_out = self.conv0_t1map(conv2m_out)
      conv0_t2map_out = self.conv0_t2map(conv2m_out)
      conv0_pdmap_out = self.conv0_pdmap(conv2m_out)
      return conv0_t1map_out, conv0_t2map_out, conv0_pdmap_out
class UNet1(nn.Module):
  def __init__(self, useBN=False):
    super(UNet1, self).__init__()

    self.conv1   = add_conv_stage(1, 32, useBN=useBN)
    self.conv2   = add_conv_stage(32, 64, useBN=useBN)
    self.conv3   = add_conv_stage(64, 128, useBN=useBN)
    self.conv4   = add_conv_stage(128, 256, useBN=useBN)
    self.conv5   = add_conv_stage(256, 512, useBN=useBN)

    self.conv4m = add_conv_stage(512, 256, useBN=useBN)
    self.conv3m = add_conv_stage(256, 128, useBN=useBN)
    self.conv2m = add_conv_stage(128, 64, useBN=useBN)
    self.conv1m = add_conv_stage(64, 32, useBN=useBN)
    self.conv0  = nn.Sequential(
        nn.Conv2d(32, 1, 3, 1, 1))

    self.max_pool = nn.MaxPool2d(2)

    self.upsample54 = upsample(512, 256)
    self.upsample43 = upsample(256, 128)
    self.upsample32 = upsample(128, 64)
    self.upsample21 = upsample(64 , 32)

    ## weight initialization
    for m in self.modules():
      if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
        if m.bias is not None:
          m.bias.data.zero_()


  def forward(self, x): 
    conv1_out = self.conv1(x)
    #return self.upsample21(conv1_out)
    conv2_out = self.conv2(self.max_pool(conv1_out))
    conv3_out = self.conv3(self.max_pool(conv2_out))
    conv4_out = self.conv4(self.max_pool(conv3_out))
    conv5_out = self.conv5(self.max_pool(conv4_out))
    
    conv5m_out = torch.cat((self.upsample54(conv5_out), conv4_out), 1)
    conv4m_out = self.conv4m(conv5m_out)

    conv4m_out_ = torch.cat((self.upsample43(conv4m_out), conv3_out), 1)
    conv3m_out = self.conv3m(conv4m_out_)

    conv3m_out_ = torch.cat((self.upsample32(conv3m_out), conv2_out), 1)
    conv2m_out = self.conv2m(conv3m_out_)

    conv2m_out_ = torch.cat((self.upsample21(conv2m_out), conv1_out), 1)
    conv1m_out = self.conv1m(conv2m_out_)

    conv0_out = self.conv0(conv1m_out)

    return conv0_out
class Unet_parmIR(nn.Module):
  '''
  加了参数tetr和IR编码的unet
  多输入多输出
  '''
  def __init__(self, useBN=False, embedding_size=32, embedding_size_ir=48):
    super(Unet_parmIR, self).__init__()
    self.embedding_layer_t1w = EmbeddingLayer(embedding_size)
    self.embedding_layer_t2w = EmbeddingLayer(embedding_size)
    self.embedding_layer_t2flair = EmbeddingLayer_IR(embedding_size_ir)
    # T1W branch
    self.conv1_t1w = add_conv_stage(1, 32, useBN=useBN)
    self.conv2_t1w = add_conv_stage(32, 64, useBN=useBN)
    self.conv3_t1w = add_conv_stage(64, 128, useBN=useBN)
    self.conv4_t1w = add_conv_stage(128, 256, useBN=useBN)
    self.conv5_t1w = add_conv_stage(256, 256, useBN=useBN)
    # T2W branch
    self.conv1_t2w = add_conv_stage(1, 32, useBN=useBN)
    self.conv2_t2w = add_conv_stage(32, 64, useBN=useBN)
    self.conv3_t2w = add_conv_stage(64, 128, useBN=useBN)
    self.conv4_t2w = add_conv_stage(128, 256, useBN=useBN)
    self.conv5_t2w = add_conv_stage(256, 256, useBN=useBN)
    # T2FLAIR branch
    self.conv1_t2flair = add_conv_stage(1, 32, useBN=useBN)
    self.conv2_t2flair = add_conv_stage(32, 64, useBN=useBN)
    self.conv3_t2flair = add_conv_stage(64, 128, useBN=useBN)
    self.conv4_t2flair = add_conv_stage(128, 256, useBN=useBN)
    self.conv5_t2flair = add_conv_stage(256, 256, useBN=useBN)

    self.conv = add_conv_stage(128*3, 128*3, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)

    self.conv4m = add_conv_stage(256*4, 256, useBN=useBN)
    self.conv3m = add_conv_stage(128*4, 128, useBN=useBN)
    self.conv2m = add_conv_stage(64*4, 64, useBN=useBN)
    self.conv1m = add_conv_stage(32*4, 32, useBN=useBN)

    self.conv0 = nn.Conv2d(32, 1, 3, 1, 1)
     # 单输出改为多输出
    self.conv0_t1map = nn.Conv2d(32, 1, 3, 1, 1)
    self.conv0_t2map = nn.Conv2d(32, 1, 3, 1, 1)
    self.conv0_pdmap = nn.Conv2d(32, 1, 3, 1, 1)
#1*1卷积将图像和参数特征图融合
    self.mlp_conv1_t1w = add_conv_stage(256+embedding_size, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    # self.mlp_conv2_t1w = add_conv_stage(128, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    self.mlp_conv1_t2w = add_conv_stage(256+embedding_size, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    # self.mlp_conv2_t2w = add_conv_stage(128, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)  
    self.mlp_conv1_t2flair = add_conv_stage(256 + embedding_size_ir, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    # self.mlp_conv2_t2flair = add_conv_stage(128, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
    self.max_pool = nn.MaxPool2d(2)
    self.upsample54 = upsample(128*3, 256)
    self.upsample43 = upsample(256, 128)
    self.upsample32 = upsample(128, 64)
    self.upsample21 = upsample(64, 32)

    # Weight initialization
    for m in self.modules():
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
            if m.bias is not None:
                m.bias.data.zero_()

  def forward(self, x_t1w, x_t2w, x_t2flair, te_t1w, tr_t1w, te_t2w, tr_t2w, te_t2flair, tr_t2flair, ir_t2flair):
      # T1W branch
      em_t1w = self.embedding_layer_t1w(te_t1w, tr_t1w)
      conv1_out_t1w = self.conv1_t1w(x_t1w)
      conv2_out_t1w = self.conv2_t1w(self.max_pool(conv1_out_t1w))
      conv3_out_t1w = self.conv3_t1w(self.max_pool(conv2_out_t1w))
      conv4_out_t1w = self.conv4_t1w(self.max_pool(conv3_out_t1w))
      conv5_out_t1w = self.conv5_t1w(self.max_pool(conv4_out_t1w))
      em0_t1w = em_t1w.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv5_out_t1w.shape[2], conv5_out_t1w.shape[3])
      add_em_t1w = torch.cat((em0_t1w, conv5_out_t1w), dim=1)   #8+256=264
      mlp_feature_t1w = self.mlp_conv1_t1w(add_em_t1w)   #128
      # out_feature_t1w = self.mlp_conv2_t2w(mlp_feature_t1w)  #64
      # T2W branch
      em_t2w = self.embedding_layer_t2w(te_t2w, tr_t2w)
      conv1_out_t2w = self.conv1_t2w(x_t2w)
      conv2_out_t2w = self.conv2_t2w(self.max_pool(conv1_out_t2w))
      conv3_out_t2w = self.conv3_t2w(self.max_pool(conv2_out_t2w))
      conv4_out_t2w = self.conv4_t2w(self.max_pool(conv3_out_t2w))
      conv5_out_t2w = self.conv5_t2w(self.max_pool(conv4_out_t2w))
      em0_t2w = em_t2w.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv5_out_t2w.shape[2], conv5_out_t2w.shape[3])
      add_em_t2w = torch.cat((em0_t2w, conv5_out_t2w), dim=1)
      mlp_feature_t2w = self.mlp_conv1_t2w(add_em_t2w)
      # out_feature_t2w = self.mlp_conv2_t2w(mlp_feature_t2w)
      # T2FLAIR branch
      em_t2flair = self.embedding_layer_t2flair(te_t2flair, tr_t2flair, ir_t2flair)
      conv1_out_t2flair = self.conv1_t2flair(x_t2flair)
      conv2_out_t2flair = self.conv2_t2flair(self.max_pool(conv1_out_t2flair))
      conv3_out_t2flair = self.conv3_t2flair(self.max_pool(conv2_out_t2flair))
      conv4_out_t2flair = self.conv4_t2flair(self.max_pool(conv3_out_t2flair))
      conv5_out_t2flair = self.conv5_t2flair(self.max_pool(conv4_out_t2flair))
      em0_t2flair = em_t2flair.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv5_out_t2flair.shape[2], conv5_out_t2flair.shape[3])
      add_em_t2flair = torch.cat((em0_t2flair, conv5_out_t2flair), dim=1)
      mlp_feature_t2flair = self.mlp_conv1_t2flair(add_em_t2flair)
      # out_feature_t2flair = self.mlp_conv2_t2flair(mlp_feature_t2flair)
      # Concatenate features from all branches
      combined_features = torch.cat((mlp_feature_t1w, mlp_feature_t2w, mlp_feature_t2flair), dim=1) #128*3
      out_feature = self.conv(combined_features)  #融合后的特征图维度128*3

      conv5m_out = torch.cat((self.upsample54(out_feature), conv4_out_t1w, conv4_out_t2w, conv4_out_t2flair), 1) #256*4=1024
      conv4m_out = self.conv4m(conv5m_out)  #256

      conv4m_out_ = torch.cat((self.upsample43(conv4m_out), conv3_out_t1w, conv3_out_t2w, conv3_out_t2flair), 1)#128*4
      conv3m_out = self.conv3m(conv4m_out_)#128

      conv3m_out_ = torch.cat((self.upsample32(conv3m_out), conv2_out_t1w, conv2_out_t2w, conv2_out_t2flair), 1)#64*4
      conv2m_out = self.conv2m(conv3m_out_)#64

      conv2m_out_ = torch.cat((self.upsample21(conv2m_out), conv1_out_t1w, conv1_out_t2w, conv1_out_t2flair), 1)#32*4
      conv1m_out = self.conv1m(conv2m_out_)#32

      # conv0_out = self.conv0(conv1m_out)
      # 分别获取三个输出
      conv0_t1map_out = self.conv0_t1map(conv1m_out)
      conv0_t2map_out = self.conv0_t2map(conv1m_out)
      conv0_pdmap_out = self.conv0_pdmap(conv1m_out)
      return conv0_t1map_out, conv0_t2map_out, conv0_pdmap_out
class Unet_parmv2(nn.Module):
    '''
    加了参数tetr编码的unet
    在一开始就把参数和图像1*1conv融合
    多输入多输出
    '''
    def __init__(self, useBN=False):
        super(Unet_parmv2, self).__init__()

        # Embedding layers
        self.embedding_layer_t1w_1 = EmbeddingLayer(8)
        self.embedding_layer_t2w_1 = EmbeddingLayer(8)
        self.embedding_layer_t2flair_1 = EmbeddingLayer_IR(12)
        self.embedding_layer_t1w_2 = EmbeddingLayer(16)
        self.embedding_layer_t2w_2 = EmbeddingLayer(16)
        self.embedding_layer_t2flair_2 = EmbeddingLayer_IR(24)
        self.embedding_layer_t1w_3 = EmbeddingLayer(32)
        self.embedding_layer_t2w_3 = EmbeddingLayer(32)
        self.embedding_layer_t2flair_3 = EmbeddingLayer_IR(48)
        # T1W branch
        self.conv1_t1w = add_conv_stage(1, 32, useBN=useBN)
        self.conv2_t1w = add_conv_stage(32, 64, useBN=useBN)
        self.conv3_t1w = add_conv_stage(64, 128, useBN=useBN)
        self.conv4_t1w = add_conv_stage(128, 256, useBN=useBN)

        # T2W branch
        self.conv1_t2w = add_conv_stage(1, 32, useBN=useBN)
        self.conv2_t2w = add_conv_stage(32, 64, useBN=useBN)
        self.conv3_t2w = add_conv_stage(64, 128, useBN=useBN)
        self.conv4_t2w = add_conv_stage(128, 256, useBN=useBN)

        # T2FLAIR branch
        self.conv1_t2flair = add_conv_stage(1, 32, useBN=useBN)
        self.conv2_t2flair = add_conv_stage(32, 64, useBN=useBN)
        self.conv3_t2flair = add_conv_stage(64, 128, useBN=useBN)
        self.conv4_t2flair = add_conv_stage(128, 256, useBN=useBN)

        # 1x1 convolution for pixel-wise fusion of image and parameters 
        self.fuse_t1w1 = add_conv_stage(40, 32, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2w1 = add_conv_stage(40, 32, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2flair1 =add_conv_stage(44, 32, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t1w2 = add_conv_stage(80, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2w2 = add_conv_stage(80, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2flair2 =add_conv_stage(88, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t1w3 = add_conv_stage(160, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2w3 = add_conv_stage(160, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2flair3 =add_conv_stage(176, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.max_pool = nn.MaxPool2d(2)
        # Fusion of different branches
        self.conv = add_conv_stage(768, 512, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        # self.conv2 = add_conv_stage(768, 256, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        
        self.conv4m = add_conv_stage(256+128*3, 256, useBN=useBN)
        self.conv3m = add_conv_stage(128+64*3, 128, useBN=useBN)
        self.conv2m = add_conv_stage(64+32*3, 64, useBN=useBN)

        # Output layers for T1map, T2map, and Pdmap
        self.conv0_t1map = nn.Conv2d(64, 1, 3, 1, 1)
        self.conv0_t2map = nn.Conv2d(64, 1, 3, 1, 1)
        self.conv0_pdmap = nn.Conv2d(64, 1, 3, 1, 1)

        # Upsample layers
        self.upsample54 = upsample(512, 256)
        self.upsample43 = upsample(256, 128)
        self.upsample32 = upsample(128, 64)

        # Weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                if m.bias is not None:
                    m.bias.data.zero_()

    def forward(self, x_t1w, x_t2w, x_t2flair, te_t1w, tr_t1w, te_t2w, tr_t2w, te_t2flair, tr_t2flair, ir_t2flair):
        # T1W branch
        conv1_out_t1w = self.conv1_t1w(x_t1w)
        # Fuse parameters after first downsampling
        conv1_out_t1w_ = self.max_pool(conv1_out_t1w)
        em_t1w1 = self.embedding_layer_t1w_1(te_t1w, tr_t1w)
        em_t1w1 = em_t1w1.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv1_out_t1w_.shape[2], conv1_out_t1w_.shape[3])
        conv1_out_t1w_ = torch.cat((conv1_out_t1w_, em_t1w1), dim=1)
        conv1_out_t1w_ = self.fuse_t1w1(conv1_out_t1w_)
        
        # Second conv layer
        conv2_out_t1w = self.conv2_t1w(conv1_out_t1w_)
        conv2_out_t1w_ = self.max_pool(conv2_out_t1w)
        em_t1w2 = self.embedding_layer_t1w_2(te_t1w, tr_t1w)
        em_t1w2 = em_t1w2.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv2_out_t1w_.shape[2], conv2_out_t1w_.shape[3])
        conv2_out_t1w_ = torch.cat((conv2_out_t1w_, em_t1w2), dim=1)
        conv2_out_t1w_ = self.fuse_t1w2(conv2_out_t1w_)
        
        # Third conv layer
        conv3_out_t1w = self.conv3_t1w(conv2_out_t1w_)
        conv3_out_t1w_ = self.max_pool(conv3_out_t1w)
        em_t1w3 = self.embedding_layer_t1w_3(te_t1w, tr_t1w)
        em_t1w3 = em_t1w3.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv3_out_t1w_.shape[2], conv3_out_t1w_.shape[3])
        conv3_out_t1w_ = torch.cat((conv3_out_t1w_, em_t1w3), dim=1)
        conv3_out_t1w_ = self.fuse_t1w3(conv3_out_t1w_)
        
        # Fourth conv layer
        conv4_out_t1w = self.conv4_t1w(conv3_out_t1w_)
        
        # T2W branch
        conv1_out_t2w = self.conv1_t2w(x_t2w)
        conv1_out_t2w_ = self.max_pool(conv1_out_t2w)
        em_t2w1 = self.embedding_layer_t2w_1(te_t2w, tr_t2w)
        em_t2w1 = em_t2w1.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv1_out_t2w_.shape[2], conv1_out_t2w_.shape[3])
        conv1_out_t2w_ = torch.cat((conv1_out_t2w_, em_t2w1), dim=1)
        conv1_out_t2w_ = self.fuse_t2w1(conv1_out_t2w_)
        
        # Second conv layer
        conv2_out_t2w = self.conv2_t2w(conv1_out_t2w_)
        conv2_out_t2w_ = self.max_pool(conv2_out_t2w)
        em_t2w2 = self.embedding_layer_t2w_2(te_t2w, tr_t2w)
        em_t2w2 = em_t2w2.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv2_out_t2w_.shape[2], conv2_out_t2w_.shape[3])
        conv2_out_t2w_ = torch.cat((conv2_out_t2w_, em_t2w2), dim=1)
        conv2_out_t2w_ = self.fuse_t2w2(conv2_out_t2w_)
        
        # Third conv layer
        conv3_out_t2w = self.conv3_t2w(conv2_out_t2w_)
        conv3_out_t2w_ = self.max_pool(conv3_out_t2w)
        em_t2w3 = self.embedding_layer_t2w_3(te_t2w, tr_t2w)
        em_t2w3 = em_t2w3.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv3_out_t2w_.shape[2], conv3_out_t2w_.shape[3])
        conv3_out_t2w_ = torch.cat((conv3_out_t2w_, em_t2w3), dim=1)
        conv3_out_t2w_ = self.fuse_t2w3(conv3_out_t2w_)
        conv4_out_t2w = self.conv4_t2w(conv3_out_t2w_)
        # T2FLAIR branch
        conv1_out_t2flair = self.conv1_t2flair(x_t2flair)
        conv1_out_t2flair_ = self.max_pool(conv1_out_t2flair)
        em_t2flair1 = self.embedding_layer_t2flair_1(te_t2flair, tr_t2flair, ir_t2flair)
        em_t2flair1 = em_t2flair1.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv1_out_t2flair_.shape[2], conv1_out_t2flair_.shape[3])
        conv1_out_t2flair_ = torch.cat((conv1_out_t2flair_, em_t2flair1), dim=1)
        conv1_out_t2flair_ = self.fuse_t2flair1(conv1_out_t2flair_)
        
        # Second conv layer
        conv2_out_t2flair = self.conv2_t2flair(conv1_out_t2flair_)
        conv2_out_t2flair_ = self.max_pool(conv2_out_t2flair)
        em_t2flair2 = self.embedding_layer_t2flair_2(te_t2flair, tr_t2flair, ir_t2flair)
        em_t2flair2 = em_t2flair2.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv2_out_t2flair_.shape[2], conv2_out_t2flair_.shape[3])
        conv2_out_t2flair_ = torch.cat((conv2_out_t2flair_, em_t2flair2), dim=1)
        conv2_out_t2flair_ = self.fuse_t2flair2(conv2_out_t2flair_)
        # Third conv layer
        conv3_out_t2flair = self.conv3_t2flair(conv2_out_t2flair_)
        conv3_out_t2flair_ = self.max_pool(conv3_out_t2flair)
        em_t2flair3 = self.embedding_layer_t2flair_3(te_t2flair, tr_t2flair, ir_t2flair)
        em_t2flair3 = em_t2flair3.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv3_out_t2flair_.shape[2], conv3_out_t2flair_.shape[3])
        conv3_out_t2flair_ = torch.cat((conv3_out_t2flair_, em_t2flair3), dim=1)
        conv3_out_t2flair_ = self.fuse_t2flair3(conv3_out_t2flair_) 
        # Fourth conv layer
        conv4_out_t2flair = self.conv4_t2flair(conv3_out_t2flair_)
        # Concatenate features from all branches
        combined_features = torch.cat((conv4_out_t1w, conv4_out_t2w, conv4_out_t2flair), dim=1)
        out_feature = self.conv(combined_features)
        # out_feature = self.conv2(out_feature1)

        # Upsampling and concatenation with earlier layersc
        conv5m_out = torch.cat((self.upsample54(out_feature), conv3_out_t1w, conv3_out_t2w, conv3_out_t2flair), 1) #256+128*3,,64*64
        conv4m_out = self.conv4m(conv5m_out)#256,128*128
        
        conv4m_out_ = torch.cat((self.upsample43(conv4m_out), conv2_out_t1w, conv2_out_t2w, conv2_out_t2flair), 1)#128+64*3,1
        conv3m_out = self.conv3m(conv4m_out_)#128
        
        conv3m_out_ = torch.cat((self.upsample32(conv3m_out), conv1_out_t1w, conv1_out_t2w, conv1_out_t2flair), 1)#64+32*3
        conv2m_out = self.conv2m(conv3m_out_)#64
        # Output maps
        t1map = self.conv0_t1map(conv2m_out)
        t2map = self.conv0_t2map(conv2m_out)
        pdmap = self.conv0_pdmap(conv2m_out)

        return t1map, t2map, pdmap


class Unet_parmv2_noFlair(nn.Module):
    '''
    加了参数tetr编码的unet
    在一开始就把参数和图像1*1conv融合
    多输入多输出
    '''
    def __init__(self, useBN=False):
        super().__init__()

        # Embedding layers
        self.embedding_layer_t1w_1 = EmbeddingLayer(8)
        self.embedding_layer_t2w_1 = EmbeddingLayer(8)
        self.embedding_layer_t1w_2 = EmbeddingLayer(16)
        self.embedding_layer_t2w_2 = EmbeddingLayer(16)
        self.embedding_layer_t1w_3 = EmbeddingLayer(32)
        self.embedding_layer_t2w_3 = EmbeddingLayer(32)
        # T1W branch
        self.conv1_t1w = add_conv_stage(1, 32, useBN=useBN)
        self.conv2_t1w = add_conv_stage(32, 64, useBN=useBN)
        self.conv3_t1w = add_conv_stage(64, 128, useBN=useBN)
        self.conv4_t1w = add_conv_stage(128, 256, useBN=useBN)

        # T2W branch
        self.conv1_t2w = add_conv_stage(1, 32, useBN=useBN)
        self.conv2_t2w = add_conv_stage(32, 64, useBN=useBN)
        self.conv3_t2w = add_conv_stage(64, 128, useBN=useBN)
        self.conv4_t2w = add_conv_stage(128, 256, useBN=useBN)

        # 1x1 convolution for pixel-wise fusion of image and parameters 
        self.fuse_t1w1 = add_conv_stage(40, 32, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2w1 = add_conv_stage(40, 32, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t1w2 = add_conv_stage(80, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2w2 = add_conv_stage(80, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t1w3 = add_conv_stage(160, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2w3 = add_conv_stage(160, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.max_pool = nn.MaxPool2d(2)
        # Fusion of different branches
        self.conv = add_conv_stage(512, 384, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        # self.conv2 = add_conv_stage(768, 256, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        
        self.conv4m = add_conv_stage(256+128*2, 256, useBN=useBN)
        self.conv3m = add_conv_stage(128+64*2, 128, useBN=useBN)
        self.conv2m = add_conv_stage(64+32*2, 64, useBN=useBN)

        # Output layers for T1map, T2map, and Pdmap
        self.conv0_t1map = nn.Conv2d(64, 1, 3, 1, 1)
        self.conv0_t2map = nn.Conv2d(64, 1, 3, 1, 1)
        self.conv0_pdmap = nn.Conv2d(64, 1, 3, 1, 1)

        # Upsample layers
        self.upsample54 = upsample(384, 256)
        self.upsample43 = upsample(256, 128)
        self.upsample32 = upsample(128, 64)

        # Weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                if m.bias is not None:
                    m.bias.data.zero_()

    def forward(self, x_t1w, x_t2w,  te_t1w, tr_t1w, te_t2w, tr_t2w):
        # T1W branch
        conv1_out_t1w = self.conv1_t1w(x_t1w)
        # Fuse parameters after first downsampling
        conv1_out_t1w_ = self.max_pool(conv1_out_t1w)
        em_t1w1 = self.embedding_layer_t1w_1(te_t1w, tr_t1w)
        em_t1w1 = em_t1w1.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv1_out_t1w_.shape[2], conv1_out_t1w_.shape[3])
        conv1_out_t1w_ = torch.cat((conv1_out_t1w_, em_t1w1), dim=1)
        conv1_out_t1w_ = self.fuse_t1w1(conv1_out_t1w_)
        
        # Second conv layer
        conv2_out_t1w = self.conv2_t1w(conv1_out_t1w_)
        conv2_out_t1w_ = self.max_pool(conv2_out_t1w)
        em_t1w2 = self.embedding_layer_t1w_2(te_t1w, tr_t1w)
        em_t1w2 = em_t1w2.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv2_out_t1w_.shape[2], conv2_out_t1w_.shape[3])
        conv2_out_t1w_ = torch.cat((conv2_out_t1w_, em_t1w2), dim=1)
        conv2_out_t1w_ = self.fuse_t1w2(conv2_out_t1w_)
        
        # Third conv layer
        conv3_out_t1w = self.conv3_t1w(conv2_out_t1w_)
        conv3_out_t1w_ = self.max_pool(conv3_out_t1w)
        em_t1w3 = self.embedding_layer_t1w_3(te_t1w, tr_t1w)
        em_t1w3 = em_t1w3.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv3_out_t1w_.shape[2], conv3_out_t1w_.shape[3])
        conv3_out_t1w_ = torch.cat((conv3_out_t1w_, em_t1w3), dim=1)
        conv3_out_t1w_ = self.fuse_t1w3(conv3_out_t1w_)
        
        # Fourth conv layer
        conv4_out_t1w = self.conv4_t1w(conv3_out_t1w_)
        
        # T2W branch
        conv1_out_t2w = self.conv1_t2w(x_t2w)
        conv1_out_t2w_ = self.max_pool(conv1_out_t2w)
        em_t2w1 = self.embedding_layer_t2w_1(te_t2w, tr_t2w)
        em_t2w1 = em_t2w1.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv1_out_t2w_.shape[2], conv1_out_t2w_.shape[3])
        conv1_out_t2w_ = torch.cat((conv1_out_t2w_, em_t2w1), dim=1)
        conv1_out_t2w_ = self.fuse_t2w1(conv1_out_t2w_)
        
        # Second conv layer
        conv2_out_t2w = self.conv2_t2w(conv1_out_t2w_)
        conv2_out_t2w_ = self.max_pool(conv2_out_t2w)
        em_t2w2 = self.embedding_layer_t2w_2(te_t2w, tr_t2w)
        em_t2w2 = em_t2w2.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv2_out_t2w_.shape[2], conv2_out_t2w_.shape[3])
        conv2_out_t2w_ = torch.cat((conv2_out_t2w_, em_t2w2), dim=1)
        conv2_out_t2w_ = self.fuse_t2w2(conv2_out_t2w_)
        
        # Third conv layer
        conv3_out_t2w = self.conv3_t2w(conv2_out_t2w_)
        conv3_out_t2w_ = self.max_pool(conv3_out_t2w)
        em_t2w3 = self.embedding_layer_t2w_3(te_t2w, tr_t2w)
        em_t2w3 = em_t2w3.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv3_out_t2w_.shape[2], conv3_out_t2w_.shape[3])
        conv3_out_t2w_ = torch.cat((conv3_out_t2w_, em_t2w3), dim=1)
        conv3_out_t2w_ = self.fuse_t2w3(conv3_out_t2w_)

        conv4_out_t2w = self.conv4_t2w(conv3_out_t2w_)
        # Concatenate features from all branches
        combined_features = torch.cat((conv4_out_t1w, conv4_out_t2w), dim=1)
        out_feature = self.conv(combined_features)
        # out_feature = self.conv2(out_feature1)

        # Upsampling and concatenation with earlier layersc
        conv5m_out = torch.cat((self.upsample54(out_feature), conv3_out_t1w, conv3_out_t2w), 1) #256+128*3,,64*64
        conv4m_out = self.conv4m(conv5m_out)#256,128*128
        
        conv4m_out_ = torch.cat((self.upsample43(conv4m_out), conv2_out_t1w, conv2_out_t2w), 1)#128+64*3,1
        conv3m_out = self.conv3m(conv4m_out_)#128
        
        conv3m_out_ = torch.cat((self.upsample32(conv3m_out), conv1_out_t1w, conv1_out_t2w), 1)#64+32*3
        conv2m_out = self.conv2m(conv3m_out_)#64
        # Output maps
        t1map = self.conv0_t1map(conv2m_out)
        t2map = self.conv0_t2map(conv2m_out)
        pdmap = self.conv0_pdmap(conv2m_out)

        return t1map, t2map, pdmap



class Unet_parmv2_BN(nn.Module):
    '''
    加了参数tetr编码的unet   BN
    在一开始就把参数和图像1*1conv融合
    多输入多输出
    '''
    def __init__(self, useBN=False):
        super(Unet_parmv2_BN, self).__init__()

        # Embedding layers
        self.embedding_layer_t1w_1 = EmbeddingLayer_BN(8)
        self.embedding_layer_t2w_1 = EmbeddingLayer_BN(8)
        self.embedding_layer_t2flair_1 = EmbeddingLayer_IR_BN(12)
        self.embedding_layer_t1w_2 = EmbeddingLayer_BN(16)
        self.embedding_layer_t2w_2 = EmbeddingLayer_BN(16)
        self.embedding_layer_t2flair_2 = EmbeddingLayer_IR_BN(24)
        self.embedding_layer_t1w_3 = EmbeddingLayer_BN(32)
        self.embedding_layer_t2w_3 = EmbeddingLayer_BN(32)
        self.embedding_layer_t2flair_3 = EmbeddingLayer_IR_BN(48)
        # T1W branch
        self.conv1_t1w = add_conv_stage(1, 32, useBN=useBN)
        self.conv2_t1w = add_conv_stage(32, 64, useBN=useBN)
        self.conv3_t1w = add_conv_stage(64, 128, useBN=useBN)
        self.conv4_t1w = add_conv_stage(128, 256, useBN=useBN)

        # T2W branch
        self.conv1_t2w = add_conv_stage(1, 32, useBN=useBN)
        self.conv2_t2w = add_conv_stage(32, 64, useBN=useBN)
        self.conv3_t2w = add_conv_stage(64, 128, useBN=useBN)
        self.conv4_t2w = add_conv_stage(128, 256, useBN=useBN)

        # T2FLAIR branch
        self.conv1_t2flair = add_conv_stage(1, 32, useBN=useBN)
        self.conv2_t2flair = add_conv_stage(32, 64, useBN=useBN)
        self.conv3_t2flair = add_conv_stage(64, 128, useBN=useBN)
        self.conv4_t2flair = add_conv_stage(128, 256, useBN=useBN)

        # 1x1 convolution for pixel-wise fusion of image and parameters 
        self.fuse_t1w1 = add_conv_stage(40, 32, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2w1 = add_conv_stage(40, 32, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2flair1 =add_conv_stage(44, 32, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t1w2 = add_conv_stage(80, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2w2 = add_conv_stage(80, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2flair2 =add_conv_stage(88, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t1w3 = add_conv_stage(160, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2w3 = add_conv_stage(160, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2flair3 =add_conv_stage(176, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.max_pool = nn.MaxPool2d(2)
        # Fusion of different branches
        self.conv = add_conv_stage(768, 512, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        # self.conv2 = add_conv_stage(768, 256, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        
        self.conv4m = add_conv_stage(256+128*3, 256, useBN=useBN)
        self.conv3m = add_conv_stage(128+64*3, 128, useBN=useBN)
        self.conv2m = add_conv_stage(64+32*3, 64, useBN=useBN)

        # Output layers for T1map, T2map, and Pdmap
        self.conv0_t1map = nn.Conv2d(64, 1, 3, 1, 1)
        self.conv0_t2map = nn.Conv2d(64, 1, 3, 1, 1)
        self.conv0_pdmap = nn.Conv2d(64, 1, 3, 1, 1)

        # Upsample layers
        self.upsample54 = upsample(512, 256)
        self.upsample43 = upsample(256, 128)
        self.upsample32 = upsample(128, 64)

        # Weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                if m.bias is not None:
                    m.bias.data.zero_()

    def forward(self, x_t1w, x_t2w, x_t2flair, te_t1w, tr_t1w, te_t2w, tr_t2w, te_t2flair, tr_t2flair, ir_t2flair):
        # T1W branch
        # em_t1w = self.embedding_layer_t1w(te_t1w, tr_t1w)
        # em_t1w = em_t1w.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, x_t1w.shape[2], x_t1w.shape[3])
        # x_t1w_fused = torch.cat((x_t1w, em_t1w), dim=1)
        # x_t1w_fused = self.fuse_t1w(x_t1w_fused)
        conv1_out_t1w = self.conv1_t1w(x_t1w)
        # Fuse parameters after first downsampling
        conv1_out_t1w_ = self.max_pool(conv1_out_t1w)
        em_t1w1 = self.embedding_layer_t1w_1(te_t1w, tr_t1w)
        em_t1w1 = em_t1w1.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv1_out_t1w_.shape[2], conv1_out_t1w_.shape[3])
        conv1_out_t1w_ = torch.cat((conv1_out_t1w_, em_t1w1), dim=1)
        conv1_out_t1w_ = self.fuse_t1w1(conv1_out_t1w_)
        
        # Second conv layer
        conv2_out_t1w = self.conv2_t1w(conv1_out_t1w_)
        
        # Fuse parameters after second downsampling
        conv2_out_t1w_ = self.max_pool(conv2_out_t1w)
        em_t1w2 = self.embedding_layer_t1w_2(te_t1w, tr_t1w)
        em_t1w2 = em_t1w2.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv2_out_t1w_.shape[2], conv2_out_t1w_.shape[3])
        conv2_out_t1w_ = torch.cat((conv2_out_t1w_, em_t1w2), dim=1)
        conv2_out_t1w_ = self.fuse_t1w2(conv2_out_t1w_)
        
        # Third conv layer
        conv3_out_t1w = self.conv3_t1w(conv2_out_t1w_)
        
        # Fuse parameters after third downsampling
        conv3_out_t1w_ = self.max_pool(conv3_out_t1w)
        em_t1w3 = self.embedding_layer_t1w_3(te_t1w, tr_t1w)
        em_t1w3 = em_t1w3.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv3_out_t1w_.shape[2], conv3_out_t1w_.shape[3])
        conv3_out_t1w_ = torch.cat((conv3_out_t1w_, em_t1w3), dim=1)
        conv3_out_t1w_ = self.fuse_t1w3(conv3_out_t1w_)
        
        # Fourth conv layer
        conv4_out_t1w = self.conv4_t1w(conv3_out_t1w_)
        
        # T2W branch
        # em_t2w = self.embedding_layer_t2w(te_t2w, tr_t2w)
        # em_t2w = em_t2w.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, x_t2w.shape[2], x_t2w.shape[3])
        # x_t2w_fused = torch.cat((x_t2w, em_t2w), dim=1)
        # x_t2w_fused = self.fuse_t2w(x_t2w_fused)
        conv1_out_t2w = self.conv1_t2w(x_t2w)
        
        # Fuse parameters after first downsampling
        conv1_out_t2w_ = self.max_pool(conv1_out_t2w)
        em_t2w1 = self.embedding_layer_t2w_1(te_t2w, tr_t2w)
        em_t2w1 = em_t2w1.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv1_out_t2w_.shape[2], conv1_out_t2w_.shape[3])
        conv1_out_t2w_ = torch.cat((conv1_out_t2w_, em_t2w1), dim=1)
        conv1_out_t2w_ = self.fuse_t2w1(conv1_out_t2w_)
        
        # Second conv layer
        conv2_out_t2w = self.conv2_t2w(conv1_out_t2w_)
        
        # Fuse parameters after second downsampling
        conv2_out_t2w_ = self.max_pool(conv2_out_t2w)
        em_t2w2 = self.embedding_layer_t2w_2(te_t2w, tr_t2w)
        em_t2w2 = em_t2w2.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv2_out_t2w_.shape[2], conv2_out_t2w_.shape[3])
        conv2_out_t2w_ = torch.cat((conv2_out_t2w_, em_t2w2), dim=1)
        conv2_out_t2w_ = self.fuse_t2w2(conv2_out_t2w_)
        
        # Third conv layer
        conv3_out_t2w = self.conv3_t2w(conv2_out_t2w_)
        
        # Fuse parameters after third downsampling
        conv3_out_t2w_ = self.max_pool(conv3_out_t2w)
        em_t2w3 = self.embedding_layer_t2w_3(te_t2w, tr_t2w)
        em_t2w3 = em_t2w3.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv3_out_t2w_.shape[2], conv3_out_t2w_.shape[3])
        conv3_out_t2w_ = torch.cat((conv3_out_t2w_, em_t2w3), dim=1)
        conv3_out_t2w_ = self.fuse_t2w3(conv3_out_t2w_)
        
        # Fourth conv layer
        conv4_out_t2w = self.conv4_t2w(conv3_out_t2w_)

        # T2FLAIR branch
        # em_t2flair = self.embedding_layer_t2flair(te_t2flair, tr_t2flair, ir_t2flair)
        # em_t2flair = em_t2flair.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, x_t2flair.shape[2], x_t2flair.shape[3])
        # x_t2flair_fused = torch.cat((x_t2flair, em_t2flair), dim=1)
        # x_t2flair_fused = self.fuse_t2flair(x_t2flair_fused)
        conv1_out_t2flair = self.conv1_t2flair(x_t2flair)
        
        # Fuse parameters after first downsampling
        conv1_out_t2flair_ = self.max_pool(conv1_out_t2flair)
        em_t2flair1 = self.embedding_layer_t2flair_1(te_t2flair, tr_t2flair, ir_t2flair)
        em_t2flair1 = em_t2flair1.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv1_out_t2flair_.shape[2], conv1_out_t2flair_.shape[3])
        conv1_out_t2flair_ = torch.cat((conv1_out_t2flair_, em_t2flair1), dim=1)
        conv1_out_t2flair_ = self.fuse_t2flair1(conv1_out_t2flair_)
        
        # Second conv layer
        conv2_out_t2flair = self.conv2_t2flair(conv1_out_t2flair_)
        
        # Fuse parameters after second downsampling
        conv2_out_t2flair_ = self.max_pool(conv2_out_t2flair)
        em_t2flair2 = self.embedding_layer_t2flair_2(te_t2flair, tr_t2flair, ir_t2flair)
        em_t2flair2 = em_t2flair2.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv2_out_t2flair_.shape[2], conv2_out_t2flair_.shape[3])
        conv2_out_t2flair_ = torch.cat((conv2_out_t2flair_, em_t2flair2), dim=1)
        conv2_out_t2flair_ = self.fuse_t2flair2(conv2_out_t2flair_)
        
        # Third conv layer
        conv3_out_t2flair = self.conv3_t2flair(conv2_out_t2flair_)
        
        # Fuse parameters after third downsampling
        conv3_out_t2flair_ = self.max_pool(conv3_out_t2flair)
        em_t2flair3 = self.embedding_layer_t2flair_3(te_t2flair, tr_t2flair, ir_t2flair)
        em_t2flair3 = em_t2flair3.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv3_out_t2flair_.shape[2], conv3_out_t2flair_.shape[3])
        conv3_out_t2flair_ = torch.cat((conv3_out_t2flair_, em_t2flair3), dim=1)
        conv3_out_t2flair_ = self.fuse_t2flair3(conv3_out_t2flair_)
        
        # Fourth conv layer
        conv4_out_t2flair = self.conv4_t2flair(conv3_out_t2flair_)

       
    ####
        # Concatenate features from all branches
        combined_features = torch.cat((conv4_out_t1w, conv4_out_t2w, conv4_out_t2flair), dim=1)
        out_feature = self.conv(combined_features)
        # out_feature = self.conv2(out_feature1)

        # Upsampling and concatenation with earlier layersc
        conv5m_out = torch.cat((self.upsample54(out_feature), conv3_out_t1w, conv3_out_t2w, conv3_out_t2flair), 1) #256+128*3,,64*64
        conv4m_out = self.conv4m(conv5m_out)#256,128*128
        
        conv4m_out_ = torch.cat((self.upsample43(conv4m_out), conv2_out_t1w, conv2_out_t2w, conv2_out_t2flair), 1)#128+64*3,1
        conv3m_out = self.conv3m(conv4m_out_)#128
        
        conv3m_out_ = torch.cat((self.upsample32(conv3m_out), conv1_out_t1w, conv1_out_t2w, conv1_out_t2flair), 1)#64+32*3
        conv2m_out = self.conv2m(conv3m_out_)#64
        # Output maps
        t1map = self.conv0_t1map(conv2m_out)
        t2map = self.conv0_t2map(conv2m_out)
        pdmap = self.conv0_pdmap(conv2m_out)

        return t1map, t2map, pdmap

class Unet_parmv2_BN1(nn.Module):
    '''
    加了参数tetr编码的unet   BN
    在一开始就把参数和图像1*1conv融合
    多输入多输出
    '''
    def __init__(self, useBN=False):
        super(Unet_parmv2_BN1, self).__init__()

        # Embedding layers
        self.embedding_layer_t1w_1 = EmbeddingLayer_BN1(128)
        self.embedding_layer_t2w_1 = EmbeddingLayer_BN1(128)
        self.embedding_layer_t2flair_1 = EmbeddingLayer_IR_BN1(128)
        self.embedding_layer_t1w_2 = EmbeddingLayer_BN1(64)
        self.embedding_layer_t2w_2 = EmbeddingLayer_BN1(64)
        self.embedding_layer_t2flair_2 = EmbeddingLayer_IR_BN1(64)
        self.embedding_layer_t1w_3 = EmbeddingLayer_BN1(32)
        self.embedding_layer_t2w_3 = EmbeddingLayer_BN1(32)
        self.embedding_layer_t2flair_3 = EmbeddingLayer_IR_BN1(32)
        # T1W branch
        self.conv1_t1w = add_conv_stage(1, 32, useBN=useBN)
        self.conv2_t1w = add_conv_stage(32, 64, useBN=useBN)
        self.conv3_t1w = add_conv_stage(64, 128, useBN=useBN)
        self.conv4_t1w = add_conv_stage(128, 256, useBN=useBN)

        # T2W branch
        self.conv1_t2w = add_conv_stage(1, 32, useBN=useBN)
        self.conv2_t2w = add_conv_stage(32, 64, useBN=useBN)
        self.conv3_t2w = add_conv_stage(64, 128, useBN=useBN)
        self.conv4_t2w = add_conv_stage(128, 256, useBN=useBN)

        # T2FLAIR branch
        self.conv1_t2flair = add_conv_stage(1, 32, useBN=useBN)
        self.conv2_t2flair = add_conv_stage(32, 64, useBN=useBN)
        self.conv3_t2flair = add_conv_stage(64, 128, useBN=useBN)
        self.conv4_t2flair = add_conv_stage(128, 256, useBN=useBN)

        # 1x1 convolution for pixel-wise fusion of image and parameters 
        self.fuse_t1w1 = add_conv_stage(34, 32, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2w1 = add_conv_stage(34, 32, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2flair1 =add_conv_stage(35, 32, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t1w2 = add_conv_stage(66, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2w2 = add_conv_stage(66, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2flair2 =add_conv_stage(67, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t1w3 = add_conv_stage(130, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2w3 = add_conv_stage(130, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2flair3 =add_conv_stage(131, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.max_pool = nn.MaxPool2d(2)
        # Fusion of different branches
        self.conv = add_conv_stage(768, 512, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        # self.conv2 = add_conv_stage(768, 256, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        
        self.conv4m = add_conv_stage(256+128*3, 256, useBN=useBN)
        self.conv3m = add_conv_stage(128+64*3, 128, useBN=useBN)
        self.conv2m = add_conv_stage(64+32*3, 64, useBN=useBN)

        # Output layers for T1map, T2map, and Pdmap
        self.conv0_t1map = nn.Conv2d(64, 1, 3, 1, 1)
        self.conv0_t2map = nn.Conv2d(64, 1, 3, 1, 1)
        self.conv0_pdmap = nn.Conv2d(64, 1, 3, 1, 1)

        # Upsample layers
        self.upsample54 = upsample(512, 256)
        self.upsample43 = upsample(256, 128)
        self.upsample32 = upsample(128, 64)

        # Weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                if m.bias is not None:
                    m.bias.data.zero_()

    def forward(self, x_t1w, x_t2w, x_t2flair, te_t1w, tr_t1w, te_t2w, tr_t2w, te_t2flair, tr_t2flair, ir_t2flair):
        # T1W branch
        # em_t1w = self.embedding_layer_t1w(te_t1w, tr_t1w)
        # em_t1w = em_t1w.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, x_t1w.shape[2], x_t1w.shape[3])
        # x_t1w_fused = torch.cat((x_t1w, em_t1w), dim=1)
        # x_t1w_fused = self.fuse_t1w(x_t1w_fused)
        conv1_out_t1w = self.conv1_t1w(x_t1w)
        # Fuse parameters after first downsampling
        conv1_out_t1w_ = self.max_pool(conv1_out_t1w)
        em_t1w1 = self.embedding_layer_t1w_1(te_t1w, tr_t1w)
        # em_t1w1 = em_t1w1.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv1_out_t1w_.shape[2], conv1_out_t1w_.shape[3])
        conv1_out_t1w_ = torch.cat((conv1_out_t1w_, em_t1w1), dim=1)
        conv1_out_t1w_ = self.fuse_t1w1(conv1_out_t1w_)
        
        # Second conv layer
        conv2_out_t1w = self.conv2_t1w(conv1_out_t1w_)
        
        # Fuse parameters after second downsampling
        conv2_out_t1w_ = self.max_pool(conv2_out_t1w)
        em_t1w2 = self.embedding_layer_t1w_2(te_t1w, tr_t1w)
        # em_t1w2 = em_t1w2.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv2_out_t1w_.shape[2], conv2_out_t1w_.shape[3])
        conv2_out_t1w_ = torch.cat((conv2_out_t1w_, em_t1w2), dim=1)
        conv2_out_t1w_ = self.fuse_t1w2(conv2_out_t1w_)
        
        # Third conv layer
        conv3_out_t1w = self.conv3_t1w(conv2_out_t1w_)
        
        # Fuse parameters after third downsampling
        conv3_out_t1w_ = self.max_pool(conv3_out_t1w)
        em_t1w3 = self.embedding_layer_t1w_3(te_t1w, tr_t1w)
        # em_t1w3 = em_t1w3.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv3_out_t1w_.shape[2], conv3_out_t1w_.shape[3])
        conv3_out_t1w_ = torch.cat((conv3_out_t1w_, em_t1w3), dim=1)
        conv3_out_t1w_ = self.fuse_t1w3(conv3_out_t1w_)
        
        # Fourth conv layer
        conv4_out_t1w = self.conv4_t1w(conv3_out_t1w_)
        
        # T2W branch
        # em_t2w = self.embedding_layer_t2w(te_t2w, tr_t2w)
        # em_t2w = em_t2w.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, x_t2w.shape[2], x_t2w.shape[3])
        # x_t2w_fused = torch.cat((x_t2w, em_t2w), dim=1)
        # x_t2w_fused = self.fuse_t2w(x_t2w_fused)
        conv1_out_t2w = self.conv1_t2w(x_t2w)
        
        # Fuse parameters after first downsampling
        conv1_out_t2w_ = self.max_pool(conv1_out_t2w)
        em_t2w1 = self.embedding_layer_t2w_1(te_t2w, tr_t2w)
        # em_t2w1 = em_t2w1.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv1_out_t2w_.shape[2], conv1_out_t2w_.shape[3])
        conv1_out_t2w_ = torch.cat((conv1_out_t2w_, em_t2w1), dim=1)
        conv1_out_t2w_ = self.fuse_t2w1(conv1_out_t2w_)
        
        # Second conv layer
        conv2_out_t2w = self.conv2_t2w(conv1_out_t2w_)
        
        # Fuse parameters after second downsampling
        conv2_out_t2w_ = self.max_pool(conv2_out_t2w)
        em_t2w2 = self.embedding_layer_t2w_2(te_t2w, tr_t2w)
        # em_t2w2 = em_t2w2.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv2_out_t2w_.shape[2], conv2_out_t2w_.shape[3])
        conv2_out_t2w_ = torch.cat((conv2_out_t2w_, em_t2w2), dim=1)
        conv2_out_t2w_ = self.fuse_t2w2(conv2_out_t2w_)
        
        # Third conv layer
        conv3_out_t2w = self.conv3_t2w(conv2_out_t2w_)
        
        # Fuse parameters after third downsampling
        conv3_out_t2w_ = self.max_pool(conv3_out_t2w)
        em_t2w3 = self.embedding_layer_t2w_3(te_t2w, tr_t2w)
        # em_t2w3 = em_t2w3.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv3_out_t2w_.shape[2], conv3_out_t2w_.shape[3])
        conv3_out_t2w_ = torch.cat((conv3_out_t2w_, em_t2w3), dim=1)
        conv3_out_t2w_ = self.fuse_t2w3(conv3_out_t2w_)
        
        # Fourth conv layer
        conv4_out_t2w = self.conv4_t2w(conv3_out_t2w_)

        # T2FLAIR branch
        # em_t2flair = self.embedding_layer_t2flair(te_t2flair, tr_t2flair, ir_t2flair)
        # em_t2flair = em_t2flair.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, x_t2flair.shape[2], x_t2flair.shape[3])
        # x_t2flair_fused = torch.cat((x_t2flair, em_t2flair), dim=1)
        # x_t2flair_fused = self.fuse_t2flair(x_t2flair_fused)
        conv1_out_t2flair = self.conv1_t2flair(x_t2flair)
        
        # Fuse parameters after first downsampling
        conv1_out_t2flair_ = self.max_pool(conv1_out_t2flair)
        em_t2flair1 = self.embedding_layer_t2flair_1(te_t2flair, tr_t2flair, ir_t2flair)
        # em_t2flair1 = em_t2flair1.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv1_out_t2flair_.shape[2], conv1_out_t2flair_.shape[3])
        conv1_out_t2flair_ = torch.cat((conv1_out_t2flair_, em_t2flair1), dim=1)
        conv1_out_t2flair_ = self.fuse_t2flair1(conv1_out_t2flair_)
        
        # Second conv layer
        conv2_out_t2flair = self.conv2_t2flair(conv1_out_t2flair_)
        
        # Fuse parameters after second downsampling
        conv2_out_t2flair_ = self.max_pool(conv2_out_t2flair)
        em_t2flair2 = self.embedding_layer_t2flair_2(te_t2flair, tr_t2flair, ir_t2flair)
        # em_t2flair2 = em_t2flair2.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv2_out_t2flair_.shape[2], conv2_out_t2flair_.shape[3])
        conv2_out_t2flair_ = torch.cat((conv2_out_t2flair_, em_t2flair2), dim=1)
        conv2_out_t2flair_ = self.fuse_t2flair2(conv2_out_t2flair_)
        
        # Third conv layer
        conv3_out_t2flair = self.conv3_t2flair(conv2_out_t2flair_)
        
        # Fuse parameters after third downsampling
        conv3_out_t2flair_ = self.max_pool(conv3_out_t2flair)
        em_t2flair3 = self.embedding_layer_t2flair_3(te_t2flair, tr_t2flair, ir_t2flair)
        # em_t2flair3 = em_t2flair3.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv3_out_t2flair_.shape[2], conv3_out_t2flair_.shape[3])
        conv3_out_t2flair_ = torch.cat((conv3_out_t2flair_, em_t2flair3), dim=1)
        conv3_out_t2flair_ = self.fuse_t2flair3(conv3_out_t2flair_)
        
        # Fourth conv layer
        conv4_out_t2flair = self.conv4_t2flair(conv3_out_t2flair_)

       
    ####
        # Concatenate features from all branches
        combined_features = torch.cat((conv4_out_t1w, conv4_out_t2w, conv4_out_t2flair), dim=1)
        out_feature = self.conv(combined_features)
        # out_feature = self.conv2(out_feature1)

        # Upsampling and concatenation with earlier layersc
        conv5m_out = torch.cat((self.upsample54(out_feature), conv3_out_t1w, conv3_out_t2w, conv3_out_t2flair), 1) #256+128*3,,64*64
        conv4m_out = self.conv4m(conv5m_out)#256,128*128
        
        conv4m_out_ = torch.cat((self.upsample43(conv4m_out), conv2_out_t1w, conv2_out_t2w, conv2_out_t2flair), 1)#128+64*3,1
        conv3m_out = self.conv3m(conv4m_out_)#128
        
        conv3m_out_ = torch.cat((self.upsample32(conv3m_out), conv1_out_t1w, conv1_out_t2w, conv1_out_t2flair), 1)#64+32*3
        conv2m_out = self.conv2m(conv3m_out_)#64
        # Output maps
        t1map = self.conv0_t1map(conv2m_out)
        t2map = self.conv0_t2map(conv2m_out)
        pdmap = self.conv0_pdmap(conv2m_out)

        return t1map, t2map, pdmap
class Unet_parmv2_tse(nn.Module):
    '''
    加了参数tetr编码的unet
    输入T1FLAIR,T2W和T2FLAIR
    '''
    def __init__(self, useBN=False):
        super(Unet_parmv2_tse, self).__init__()

        # Embedding layers
        self.embedding_layer_t1w_1 = EmbeddingLayer_IR(12)
        self.embedding_layer_t2w_1 = EmbeddingLayer(8)
        self.embedding_layer_t2flair_1 = EmbeddingLayer_IR(12)
        self.embedding_layer_t1w_2 = EmbeddingLayer_IR(24)
        self.embedding_layer_t2w_2 = EmbeddingLayer(16)
        self.embedding_layer_t2flair_2 = EmbeddingLayer_IR(24)
        self.embedding_layer_t1w_3 = EmbeddingLayer_IR(48)
        self.embedding_layer_t2w_3 = EmbeddingLayer(32)
        self.embedding_layer_t2flair_3 = EmbeddingLayer_IR(48)
        # T1W branch
        self.conv1_t1w = add_conv_stage(1, 32, useBN=useBN)
        self.conv2_t1w = add_conv_stage(32, 64, useBN=useBN)
        self.conv3_t1w = add_conv_stage(64, 128, useBN=useBN)
        self.conv4_t1w = add_conv_stage(128, 256, useBN=useBN)

        # T2W branch
        self.conv1_t2w = add_conv_stage(1, 32, useBN=useBN)
        self.conv2_t2w = add_conv_stage(32, 64, useBN=useBN)
        self.conv3_t2w = add_conv_stage(64, 128, useBN=useBN)
        self.conv4_t2w = add_conv_stage(128, 256, useBN=useBN)

        # T2FLAIR branch
        self.conv1_t2flair = add_conv_stage(1, 32, useBN=useBN)
        self.conv2_t2flair = add_conv_stage(32, 64, useBN=useBN)
        self.conv3_t2flair = add_conv_stage(64, 128, useBN=useBN)
        self.conv4_t2flair = add_conv_stage(128, 256, useBN=useBN)

        # 1x1 convolution for pixel-wise fusion of image and parameters 
        self.fuse_t1w1 = add_conv_stage(44, 32, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2w1 = add_conv_stage(40, 32, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2flair1 =add_conv_stage(44, 32, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t1w2 = add_conv_stage(88, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2w2 = add_conv_stage(80, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2flair2 =add_conv_stage(88, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t1w3 = add_conv_stage(176, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2w3 = add_conv_stage(160, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2flair3 =add_conv_stage(176, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.max_pool = nn.MaxPool2d(2)
        # Fusion of different branches
        self.conv = add_conv_stage(768, 512, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        # self.conv2 = add_conv_stage(768, 256, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        
        self.conv4m = add_conv_stage(256+128*3, 256, useBN=useBN)
        self.conv3m = add_conv_stage(128+64*3, 128, useBN=useBN)
        self.conv2m = add_conv_stage(64+32*3, 64, useBN=useBN)

        # Output layers for T1map, T2map, and Pdmap
        self.conv0_t1map = nn.Conv2d(64, 1, 3, 1, 1)
        self.conv0_t2map = nn.Conv2d(64, 1, 3, 1, 1)
        self.conv0_pdmap = nn.Conv2d(64, 1, 3, 1, 1)

        # Upsample layers
        self.upsample54 = upsample(512, 256)
        self.upsample43 = upsample(256, 128)
        self.upsample32 = upsample(128, 64)

        # Weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                if m.bias is not None:
                    m.bias.data.zero_()

    def forward(self, x_t1w, x_t2w, x_t2flair, te_t1w, tr_t1w, ir_t1w, te_t2w, tr_t2w, te_t2flair, tr_t2flair, ir_t2flair):
        # T1W branch
        # em_t1w = self.embedding_layer_t1w(te_t1w, tr_t1w)
        # em_t1w = em_t1w.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, x_t1w.shape[2], x_t1w.shape[3])
        # x_t1w_fused = torch.cat((x_t1w, em_t1w), dim=1)
        # x_t1w_fused = self.fuse_t1w(x_t1w_fused)
        conv1_out_t1w = self.conv1_t1w(x_t1w)
        # Fuse parameters after first downsampling
        conv1_out_t1w_ = self.max_pool(conv1_out_t1w)
        em_t1w1 = self.embedding_layer_t1w_1(te_t1w, tr_t1w, ir_t1w)
        em_t1w1 = em_t1w1.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv1_out_t1w_.shape[2], conv1_out_t1w_.shape[3])
        conv1_out_t1w_ = torch.cat((conv1_out_t1w_, em_t1w1), dim=1)
        conv1_out_t1w_ = self.fuse_t1w1(conv1_out_t1w_)
        
        # Second conv layer
        conv2_out_t1w = self.conv2_t1w(conv1_out_t1w_)
        
        # Fuse parameters after second downsampling
        conv2_out_t1w_ = self.max_pool(conv2_out_t1w)
        em_t1w2 = self.embedding_layer_t1w_2(te_t1w, tr_t1w, ir_t1w)
        em_t1w2 = em_t1w2.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv2_out_t1w_.shape[2], conv2_out_t1w_.shape[3])
        conv2_out_t1w_ = torch.cat((conv2_out_t1w_, em_t1w2), dim=1)
        conv2_out_t1w_ = self.fuse_t1w2(conv2_out_t1w_)
        
        # Third conv layer
        conv3_out_t1w = self.conv3_t1w(conv2_out_t1w_)
        
        # Fuse parameters after third downsampling
        conv3_out_t1w_ = self.max_pool(conv3_out_t1w)
        em_t1w3 = self.embedding_layer_t1w_3(te_t1w, tr_t1w, ir_t1w)
        em_t1w3 = em_t1w3.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv3_out_t1w_.shape[2], conv3_out_t1w_.shape[3])
        conv3_out_t1w_ = torch.cat((conv3_out_t1w_, em_t1w3), dim=1)
        conv3_out_t1w_ = self.fuse_t1w3(conv3_out_t1w_)
        conv4_out_t1w = self.conv4_t1w(conv3_out_t1w_)
        conv1_out_t2w = self.conv1_t2w(x_t2w)
        # Fuse parameters after first downsampling
        conv1_out_t2w_ = self.max_pool(conv1_out_t2w)
        em_t2w1 = self.embedding_layer_t2w_1(te_t2w, tr_t2w)
        em_t2w1 = em_t2w1.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv1_out_t2w_.shape[2], conv1_out_t2w_.shape[3])
        conv1_out_t2w_ = torch.cat((conv1_out_t2w_, em_t2w1), dim=1)
        conv1_out_t2w_ = self.fuse_t2w1(conv1_out_t2w_)

        conv2_out_t2w = self.conv2_t2w(conv1_out_t2w_)
        
        # Fuse parameters after second downsampling
        conv2_out_t2w_ = self.max_pool(conv2_out_t2w)
        em_t2w2 = self.embedding_layer_t2w_2(te_t2w, tr_t2w)
        em_t2w2 = em_t2w2.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv2_out_t2w_.shape[2], conv2_out_t2w_.shape[3])
        conv2_out_t2w_ = torch.cat((conv2_out_t2w_, em_t2w2), dim=1)
        conv2_out_t2w_ = self.fuse_t2w2(conv2_out_t2w_)
        
        # Third conv layer
        conv3_out_t2w = self.conv3_t2w(conv2_out_t2w_)
        
        # Fuse parameters after third downsampling
        conv3_out_t2w_ = self.max_pool(conv3_out_t2w)
        em_t2w3 = self.embedding_layer_t2w_3(te_t2w, tr_t2w)
        em_t2w3 = em_t2w3.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv3_out_t2w_.shape[2], conv3_out_t2w_.shape[3])
        conv3_out_t2w_ = torch.cat((conv3_out_t2w_, em_t2w3), dim=1)
        conv3_out_t2w_ = self.fuse_t2w3(conv3_out_t2w_)
        
        # Fourth conv layer
        conv4_out_t2w = self.conv4_t2w(conv3_out_t2w_)

        conv1_out_t2flair = self.conv1_t2flair(x_t2flair)
        
        # Fuse parameters after first downsampling
        conv1_out_t2flair_ = self.max_pool(conv1_out_t2flair)
        em_t2flair1 = self.embedding_layer_t2flair_1(te_t2flair, tr_t2flair, ir_t2flair)
        em_t2flair1 = em_t2flair1.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv1_out_t2flair_.shape[2], conv1_out_t2flair_.shape[3])
        conv1_out_t2flair_ = torch.cat((conv1_out_t2flair_, em_t2flair1), dim=1)
        conv1_out_t2flair_ = self.fuse_t2flair1(conv1_out_t2flair_)
        
        # Second conv layer
        conv2_out_t2flair = self.conv2_t2flair(conv1_out_t2flair_)
        
        # Fuse parameters after second downsampling
        conv2_out_t2flair_ = self.max_pool(conv2_out_t2flair)
        em_t2flair2 = self.embedding_layer_t2flair_2(te_t2flair, tr_t2flair, ir_t2flair)
        em_t2flair2 = em_t2flair2.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv2_out_t2flair_.shape[2], conv2_out_t2flair_.shape[3])
        conv2_out_t2flair_ = torch.cat((conv2_out_t2flair_, em_t2flair2), dim=1)
        conv2_out_t2flair_ = self.fuse_t2flair2(conv2_out_t2flair_)
        
        # Third conv layer
        conv3_out_t2flair = self.conv3_t2flair(conv2_out_t2flair_)
        
        # Fuse parameters after third downsampling
        conv3_out_t2flair_ = self.max_pool(conv3_out_t2flair)
        em_t2flair3 = self.embedding_layer_t2flair_3(te_t2flair, tr_t2flair, ir_t2flair)
        em_t2flair3 = em_t2flair3.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv3_out_t2flair_.shape[2], conv3_out_t2flair_.shape[3])
        conv3_out_t2flair_ = torch.cat((conv3_out_t2flair_, em_t2flair3), dim=1)
        conv3_out_t2flair_ = self.fuse_t2flair3(conv3_out_t2flair_)
        
        # Fourth conv layer
        conv4_out_t2flair = self.conv4_t2flair(conv3_out_t2flair_)

        combined_features = torch.cat((conv4_out_t1w, conv4_out_t2w, conv4_out_t2flair), dim=1)
        out_feature = self.conv(combined_features)
        # out_feature = self.conv2(out_feature1)

        # Upsampling and concatenation with earlier layersc
        conv5m_out = torch.cat((self.upsample54(out_feature), conv3_out_t1w, conv3_out_t2w, conv3_out_t2flair), 1) #256+128*3,,64*64
        conv4m_out = self.conv4m(conv5m_out)#256,128*128
        
        conv4m_out_ = torch.cat((self.upsample43(conv4m_out), conv2_out_t1w, conv2_out_t2w, conv2_out_t2flair), 1)#128+64*3,1
        conv3m_out = self.conv3m(conv4m_out_)#128
        
        conv3m_out_ = torch.cat((self.upsample32(conv3m_out), conv1_out_t1w, conv1_out_t2w, conv1_out_t2flair), 1)#64+32*3
        conv2m_out = self.conv2m(conv3m_out_)#64
        # Output maps
        t1map = self.conv0_t1map(conv2m_out)
        t2map = self.conv0_t2map(conv2m_out)
        pdmap = self.conv0_pdmap(conv2m_out)

        return t1map, t2map, pdmap
class Unet_parmv3(nn.Module):
    '''
    在parmv2的基础上在下采的最后一层加入参数编码
    '''
    def __init__(self, useBN=False):
        super(Unet_parmv3, self).__init__()

        # Embedding layers
        self.embedding_layer_t1w_1 = EmbeddingLayer(8)
        self.embedding_layer_t2w_1 = EmbeddingLayer(8)
        self.embedding_layer_t2flair_1 = EmbeddingLayer_IR(12)
        self.embedding_layer_t1w_2 = EmbeddingLayer(16)
        self.embedding_layer_t2w_2 = EmbeddingLayer(16)
        self.embedding_layer_t2flair_2 = EmbeddingLayer_IR(24)
        self.embedding_layer_t1w_3 = EmbeddingLayer(32)
        self.embedding_layer_t2w_3 = EmbeddingLayer(32)
        self.embedding_layer_t2flair_3 = EmbeddingLayer_IR(48)
        # T1W branch
        self.conv1_t1w = add_conv_stage(1, 32, useBN=useBN)
        self.conv2_t1w = add_conv_stage(32, 64, useBN=useBN)
        self.conv3_t1w = add_conv_stage(64, 128, useBN=useBN)
        self.conv4_t1w = add_conv_stage(128, 256, useBN=useBN)

        # T2W branch
        self.conv1_t2w = add_conv_stage(1, 32, useBN=useBN)
        self.conv2_t2w = add_conv_stage(32, 64, useBN=useBN)
        self.conv3_t2w = add_conv_stage(64, 128, useBN=useBN)
        self.conv4_t2w = add_conv_stage(128, 256, useBN=useBN)

        # T2FLAIR branch
        self.conv1_t2flair = add_conv_stage(1, 32, useBN=useBN)
        self.conv2_t2flair = add_conv_stage(32, 64, useBN=useBN)
        self.conv3_t2flair = add_conv_stage(64, 128, useBN=useBN)
        self.conv4_t2flair = add_conv_stage(128, 256, useBN=useBN)

        # 1x1 convolution for pixel-wise fusion of image and parameters 
        self.fuse_t1w1 = add_conv_stage(40, 32, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2w1 = add_conv_stage(40, 32, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2flair1 =add_conv_stage(44, 32, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t1w2 = add_conv_stage(80, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2w2 = add_conv_stage(80, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2flair2 =add_conv_stage(88, 64, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t1w3 = add_conv_stage(160, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2w3 = add_conv_stage(160, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.fuse_t2flair3 =add_conv_stage(176, 128, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.max_pool = nn.MaxPool2d(2)
        # Fusion of different branches
        self.conv = add_conv_stage(880, 512, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        self.conv_parm = add_conv_stage(112, 112, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        # self.conv2 = add_conv_stage(768, 256, kernel_size=1, stride=1, padding=0, bias=True, useBN=useBN)
        
        self.conv4m = add_conv_stage(256+128*3, 256, useBN=useBN)
        self.conv3m = add_conv_stage(128+64*3, 128, useBN=useBN)
        self.conv2m = add_conv_stage(64+32*3, 64, useBN=useBN)

        # Output layers for T1map, T2map, and Pdmap
        self.conv0_t1map = nn.Conv2d(64, 1, 3, 1, 1)
        self.conv0_t2map = nn.Conv2d(64, 1, 3, 1, 1)
        self.conv0_pdmap = nn.Conv2d(64, 1, 3, 1, 1)

        # Upsample layers
        self.upsample54 = upsample(512, 256)
        self.upsample43 = upsample(256, 128)
        self.upsample32 = upsample(128, 64)

        # Weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                if m.bias is not None:
                    m.bias.data.zero_()

    def forward(self, x_t1w, x_t2w, x_t2flair, te_t1w, tr_t1w, te_t2w, tr_t2w, te_t2flair, tr_t2flair, ir_t2flair):
        # T1W branch
        conv1_out_t1w = self.conv1_t1w(x_t1w)
        # Fuse parameters after first downsampling
        conv1_out_t1w_ = self.max_pool(conv1_out_t1w)
        em_t1w1 = self.embedding_layer_t1w_1(te_t1w, tr_t1w)
        em_t1w1 = em_t1w1.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv1_out_t1w_.shape[2], conv1_out_t1w_.shape[3])
        conv1_out_t1w_ = torch.cat((conv1_out_t1w_, em_t1w1), dim=1)
        conv1_out_t1w_ = self.fuse_t1w1(conv1_out_t1w_)
        
        # Second conv layer
        conv2_out_t1w = self.conv2_t1w(conv1_out_t1w_)
        conv2_out_t1w_ = self.max_pool(conv2_out_t1w)
        em_t1w2 = self.embedding_layer_t1w_2(te_t1w, tr_t1w)
        em_t1w2 = em_t1w2.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv2_out_t1w_.shape[2], conv2_out_t1w_.shape[3])
        conv2_out_t1w_ = torch.cat((conv2_out_t1w_, em_t1w2), dim=1)
        conv2_out_t1w_ = self.fuse_t1w2(conv2_out_t1w_)
        
        # Third conv layer
        conv3_out_t1w = self.conv3_t1w(conv2_out_t1w_)
        conv3_out_t1w_ = self.max_pool(conv3_out_t1w)
        em_t1w3 = self.embedding_layer_t1w_3(te_t1w, tr_t1w)
        em_t1w3 = em_t1w3.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv3_out_t1w_.shape[2], conv3_out_t1w_.shape[3])
        conv3_out_t1w_ = torch.cat((conv3_out_t1w_, em_t1w3), dim=1)
        conv3_out_t1w_ = self.fuse_t1w3(conv3_out_t1w_)
        
        # Fourth conv layer
        conv4_out_t1w = self.conv4_t1w(conv3_out_t1w_)
        
        # T2W branch
        conv1_out_t2w = self.conv1_t2w(x_t2w)
        conv1_out_t2w_ = self.max_pool(conv1_out_t2w)
        em_t2w1 = self.embedding_layer_t2w_1(te_t2w, tr_t2w)
        em_t2w1 = em_t2w1.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv1_out_t2w_.shape[2], conv1_out_t2w_.shape[3])
        conv1_out_t2w_ = torch.cat((conv1_out_t2w_, em_t2w1), dim=1)
        conv1_out_t2w_ = self.fuse_t2w1(conv1_out_t2w_)
        
        # Second conv layer
        conv2_out_t2w = self.conv2_t2w(conv1_out_t2w_)
        conv2_out_t2w_ = self.max_pool(conv2_out_t2w)
        em_t2w2 = self.embedding_layer_t2w_2(te_t2w, tr_t2w)
        em_t2w2 = em_t2w2.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv2_out_t2w_.shape[2], conv2_out_t2w_.shape[3])
        conv2_out_t2w_ = torch.cat((conv2_out_t2w_, em_t2w2), dim=1)
        conv2_out_t2w_ = self.fuse_t2w2(conv2_out_t2w_)
        
        # Third conv layer
        conv3_out_t2w = self.conv3_t2w(conv2_out_t2w_)
        conv3_out_t2w_ = self.max_pool(conv3_out_t2w)
        em_t2w3 = self.embedding_layer_t2w_3(te_t2w, tr_t2w)
        em_t2w3 = em_t2w3.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv3_out_t2w_.shape[2], conv3_out_t2w_.shape[3])
        conv3_out_t2w_ = torch.cat((conv3_out_t2w_, em_t2w3), dim=1)
        conv3_out_t2w_ = self.fuse_t2w3(conv3_out_t2w_)
        conv4_out_t2w = self.conv4_t2w(conv3_out_t2w_)
        # T2FLAIR branch
        conv1_out_t2flair = self.conv1_t2flair(x_t2flair)
        conv1_out_t2flair_ = self.max_pool(conv1_out_t2flair)
        em_t2flair1 = self.embedding_layer_t2flair_1(te_t2flair, tr_t2flair, ir_t2flair)
        em_t2flair1 = em_t2flair1.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv1_out_t2flair_.shape[2], conv1_out_t2flair_.shape[3])
        conv1_out_t2flair_ = torch.cat((conv1_out_t2flair_, em_t2flair1), dim=1)
        conv1_out_t2flair_ = self.fuse_t2flair1(conv1_out_t2flair_)
        
        # Second conv layer
        conv2_out_t2flair = self.conv2_t2flair(conv1_out_t2flair_)
        conv2_out_t2flair_ = self.max_pool(conv2_out_t2flair)
        em_t2flair2 = self.embedding_layer_t2flair_2(te_t2flair, tr_t2flair, ir_t2flair)
        em_t2flair2 = em_t2flair2.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv2_out_t2flair_.shape[2], conv2_out_t2flair_.shape[3])
        conv2_out_t2flair_ = torch.cat((conv2_out_t2flair_, em_t2flair2), dim=1)
        conv2_out_t2flair_ = self.fuse_t2flair2(conv2_out_t2flair_)
        # Third conv layer
        conv3_out_t2flair = self.conv3_t2flair(conv2_out_t2flair_)
        conv3_out_t2flair_ = self.max_pool(conv3_out_t2flair)
        em_t2flair3 = self.embedding_layer_t2flair_3(te_t2flair, tr_t2flair, ir_t2flair)
        em_t2flair3 = em_t2flair3.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, conv3_out_t2flair_.shape[2], conv3_out_t2flair_.shape[3])
        conv3_out_t2flair_ = torch.cat((conv3_out_t2flair_, em_t2flair3), dim=1)
        conv3_out_t2flair_ = self.fuse_t2flair3(conv3_out_t2flair_) 
        # Fourth conv layer
        conv4_out_t2flair = self.conv4_t2flair(conv3_out_t2flair_)
        # Concatenate features from all branches
        em_all_parm_ = torch.cat((em_t1w3, em_t2w3, em_t2flair3), dim=1)
        em_all_parm = self.conv_parm(em_all_parm_)
        combined_features = torch.cat((conv4_out_t1w, conv4_out_t2w, conv4_out_t2flair, em_all_parm), dim=1)
        out_feature = self.conv(combined_features)
        # out_feature = self.conv2(out_feature1)

        # Upsampling and concatenation with earlier layersc
        conv5m_out = torch.cat((self.upsample54(out_feature), conv3_out_t1w, conv3_out_t2w, conv3_out_t2flair), 1) #256+128*3,,64*64
        conv4m_out = self.conv4m(conv5m_out)#256,128*128
        
        conv4m_out_ = torch.cat((self.upsample43(conv4m_out), conv2_out_t1w, conv2_out_t2w, conv2_out_t2flair), 1)#128+64*3,1
        conv3m_out = self.conv3m(conv4m_out_)#128
        
        conv3m_out_ = torch.cat((self.upsample32(conv3m_out), conv1_out_t1w, conv1_out_t2w, conv1_out_t2flair), 1)#64+32*3
        conv2m_out = self.conv2m(conv3m_out_)#64
        # Output maps
        t1map = self.conv0_t1map(conv2m_out)
        t2map = self.conv0_t2map(conv2m_out)
        pdmap = self.conv0_pdmap(conv2m_out)

        return t1map, t2map, pdmap
class ResnetGenerator(nn.Module):
    def __init__(self, input_nc, output_nc, ngf=64, norm_layer=nn.BatchNorm2d, use_dropout=False, n_blocks=9, gpu_ids=[], padding_type='reflect'):
        assert(n_blocks >= 0)
        super(ResnetGenerator, self).__init__()
        self.input_nc = input_nc
        self.output_nc = output_nc
        self.ngf = ngf
        self.gpu_ids = gpu_ids
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        model = [nn.ReflectionPad2d(3),
                 nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0,
                           bias=use_bias),
                 norm_layer(ngf),
                 nn.ReLU(True)]
        
        n_downsampling = 2

        for i in range(n_downsampling):
            mult = 2**i
            model += [nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3,
                                stride=2, padding=1, bias=use_bias),
                      norm_layer(ngf * mult * 2),
                      nn.ReLU(True)]
       

        mult = 2**n_downsampling
        for i in range(n_blocks):
            model += [ResnetBlock(ngf * mult, padding_type=padding_type, norm_layer=norm_layer, use_dropout=use_dropout, use_bias=use_bias)]


        for i in range(n_downsampling):
            mult = 2**(n_downsampling - i)
            model += [nn.ConvTranspose2d(ngf * mult, int(ngf * mult / 2),
                                         kernel_size=3, stride=2,
                                         padding=1, output_padding=1,
                                         bias=use_bias),
                      norm_layer(int(ngf * mult / 2)),
                      nn.ReLU(True)]

                
        model += [nn.ReflectionPad2d(3)]
        model += [nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0)]
        model += [nn.Tanh()]

        self.model = nn.Sequential(*model)

    def forward(self, input):
        if self.gpu_ids and isinstance(input.data, torch.cuda.FloatTensor):
            return nn.parallel.data_parallel(self.model, input, self.gpu_ids)
        else:
            
            return self.model(input)


# Define a resnet block
class ResnetBlock(nn.Module):
    def __init__(self, dim, padding_type, norm_layer, use_dropout, use_bias):
        super(ResnetBlock, self).__init__()
        self.conv_block = self.build_conv_block(dim, padding_type, norm_layer, use_dropout, use_bias)

    def build_conv_block(self, dim, padding_type, norm_layer, use_dropout, use_bias):
        conv_block = []
        p = 0
        if padding_type == 'reflect':
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1
        else:
            raise NotImplementedError('padding [%s] is not implemented' % padding_type)

        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=p, bias=use_bias),
                       norm_layer(dim),
                       nn.ReLU(True)]
        if use_dropout:
            conv_block += [nn.Dropout(0.5)]

        p = 0
        if padding_type == 'reflect':
            conv_block += [nn.ReflectionPad2d(1)]
        elif padding_type == 'replicate':
            conv_block += [nn.ReplicationPad2d(1)]
        elif padding_type == 'zero':
            p = 1
        else:
            raise NotImplementedError('padding [%s] is not implemented' % padding_type)
        conv_block += [nn.Conv2d(dim, dim, kernel_size=3, padding=p, bias=use_bias),
                       norm_layer(dim)]

        return nn.Sequential(*conv_block)

    def forward(self, x):
        out = x + self.conv_block(x)
        return out