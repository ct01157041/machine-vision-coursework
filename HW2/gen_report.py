"""Generate report content by editing the unpacked template XML."""

with open("unpacked_template/word/document.xml", "r", encoding="utf-8") as f:
    content = f.read()

def p(text):
    return f'<w:p w:rsidR="00AA0001" w:rsidRDefault="00AA0001"><w:r><w:rPr><w:rFonts w:ascii="標楷體" w:eastAsia="標楷體" w:hAnsi="標楷體"/></w:rPr><w:t>{text}</w:t></w:r></w:p>'

def p_bold(text):
    return f'<w:p w:rsidR="00AA0001" w:rsidRDefault="00AA0001"><w:r><w:rPr><w:rFonts w:ascii="標楷體" w:eastAsia="標楷體" w:hAnsi="標楷體"/><w:b/><w:bCs/></w:rPr><w:t>{text}</w:t></w:r></w:p>'

def p_code(text):
    return f'<w:p w:rsidR="00AA0001" w:rsidRDefault="00AA0001"><w:pPr><w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/></w:pPr><w:r><w:rPr><w:rFonts w:ascii="Consolas" w:eastAsia="標楷體" w:hAnsi="Consolas"/><w:sz w:val="20"/></w:rPr><w:t xml:space="preserve">{text}</w:t></w:r></w:p>'

def heading2(text):
    return f'<w:p w:rsidR="00AA0001" w:rsidRDefault="00AA0001"><w:pPr><w:pStyle w:val="2"/></w:pPr><w:r><w:rPr><w:rFonts w:hint="eastAsia"/></w:rPr><w:t>{text}</w:t></w:r></w:p>'

def empty_p():
    return '<w:p w:rsidR="00AA0001" w:rsidRDefault="00AA0001"/>'

def image_p(rId, doc_id, name, cx, cy):
    return (
        f'<w:p w:rsidR="00AA0001" w:rsidRDefault="00AA0001">'
        f'<w:pPr><w:jc w:val="center"/></w:pPr>'
        f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
        f'<wp:extent cx="{cx}" cy="{cy}"/>'
        f'<wp:effectExtent l="0" t="0" r="0" b="0"/>'
        f'<wp:docPr id="{doc_id}" name="{name}"/>'
        f'<wp:cNvGraphicFramePr>'
        f'<a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/>'
        f'</wp:cNvGraphicFramePr>'
        f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        f'<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f'<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f'<pic:nvPicPr><pic:cNvPr id="{doc_id}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rId}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
        f'</pic:pic></a:graphicData></a:graphic>'
        f'</wp:inline></w:drawing></w:r></w:p>'
    )

# Image: 2385x1675 px, content width = (11906-3600)*635 EMU
cx = 5274310
cy = int(cx * 1675 / 2385)

# ==================== Chapter 1 ====================
ch1 = ""
ch1 += heading2("演算法概述")
ch1 += p("本作業使用 Keras 實作 Unsharp Masking 影像銳化技術。其核心公式為：")
ch1 += p_bold("output = input + k × (input - gaussian_blur(input))")
ch1 += p("其中 gaussian_blur 使用 5×5 的高斯卷積核進行模糊，k 為銳化強度參數。input - gaussian_blur(input) 代表高頻細節（邊緣資訊），乘以 k 放大後加回原圖即可達到銳化效果。k 越大銳化越強，但也會放大雜訊。")
ch1 += empty_p()

ch1 += heading2("高斯核的產生")
ch1 += p("使用 NumPy 產生 5×5 高斯核，sigma=1.0，並正規化使總和為 1：")
ch1 += p_code("def gaussian_kernel_2d(size=5, sigma=1.0):")
ch1 += p_code("    k = size // 2")
ch1 += p_code("    ax = np.arange(-k, k + 1, dtype=np.float32)")
ch1 += p_code("    xx, yy = np.meshgrid(ax, ax)")
ch1 += p_code("    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))")
ch1 += p_code("    return kernel / kernel.sum()")
ch1 += p("此核值以自訂 initializer 函式注入 Conv2D 層，設定 model.trainable = False 確保權重固定不訓練。")
ch1 += empty_p()

ch1 += heading2("Version 1：RGB 各 Channel 分別銳化")
ch1 += p("Version 1 使用 DepthwiseConv2D 對 R、G、B 三個 channel 各自套用高斯模糊。Depthwise 卷積的特性是每個 channel 獨立與自己的 kernel 做卷積，互不影響。模型建構的關鍵程式如下：")
ch1 += p_code('def build_model():')
ch1 += p_code('    ins = keras.layers.Input(shape=(None,None,3), name="Input")')
ch1 += p_code('    k   = keras.layers.Input(shape=(1,), name="k")')
ch1 += p_code('    x1  = keras.layers.DepthwiseConv2D((5,5),')
ch1 += p_code('              depthwise_initializer=depthwise_gaussian_initializer,')
ch1 += p_code('              use_bias=False, padding="same", name="GaussianBlur")(ins)')
ch1 += p_code('    outs = ins + k * (ins - x1)')
ch1 += p_code('    model = keras.Model(inputs=[ins,k], outputs=outs, name="Version1")')
ch1 += p("DepthwiseConv2D 的 kernel shape 為 (5, 5, 3, 1)，代表 3 個 channel 各有一份 5×5 的高斯核。")
ch1 += empty_p()

ch1 += heading2("Version 2：YUV 色彩空間銳化")
ch1 += p("Version 2 的流程為：RGB → YUV → 對 Y channel 做銳化 → YUV → RGB。色彩空間轉換使用 1×1 的 Conv2D 實現矩陣乘法，採用 BT.601 標準轉換矩陣。模型建構的關鍵程式如下：")
ch1 += p_code('def build_model():')
ch1 += p_code('    ins = keras.layers.Input(shape=(None,None,3), name="Input")')
ch1 += p_code('    k   = keras.layers.Input(shape=(1,), name="k")')
ch1 += p_code('    # RGB to YUV (1x1 Conv2D = matrix multiply per pixel)')
ch1 += p_code('    yuv = keras.layers.Conv2D(3, (1,1),')
ch1 += p_code('              kernel_initializer=rgb2yuv_initializer, ...)(ins)')
ch1 += p_code('    # Gaussian blur only on Y channel')
ch1 += p_code('    y_blur = keras.layers.Conv2D(1, (5,5),')
ch1 += p_code('              kernel_initializer=gaussian_initializer, ...)(yuv[...,:1])')
ch1 += p_code('    # Unsharp masking on Y, keep U/V unchanged')
ch1 += p_code('    yuv_enhanced = Concatenate()(')
ch1 += p_code('        [yuv[...,:1] + (yuv[...,:1] - y_blur) * k, yuv[...,1:]])')
ch1 += p_code('    # YUV to RGB')
ch1 += p_code('    outs = keras.layers.Conv2D(3, (1,1),')
ch1 += p_code('              kernel_initializer=yuv2rgb_initializer, ...)(yuv_enhanced)')
ch1 += p("此版本只對亮度（Y）做銳化，色度（U、V）保持不變，因此不會產生色偏，適用於需要保留色彩準確度的場景。")
ch1 += empty_p()

# ==================== Chapter 2 ====================
ch2 = ""
ch2 += p("以下分別展示 Version 1 與 Version 2 在三張測試影像上、搭配不同 k 值 (k=1, 5, 10) 的銳化結果。")
ch2 += empty_p()
ch2 += p_bold("Version 1 結果（RGB 各 Channel 分別銳化）：")
ch2 += image_p("rId12", 1, "v1_grid", cx, cy)
ch2 += empty_p()
ch2 += p_bold("Version 2 結果（YUV 色彩空間銳化）：")
ch2 += image_p("rId13", 2, "v2_grid", cx, cy)
ch2 += empty_p()
ch2 += p("從結果可以觀察到：")
ch2 += p("1. k=1 時銳化效果溫和，邊緣細節略有提升，整體自然。")
ch2 += p("2. k=5 時銳化明顯，物體輪廓與紋理更加清晰，但開始出現些微雜訊放大。")
ch2 += p("3. k=10 時過度銳化，雜訊被大幅放大，產生明顯的人工痕跡（artifact）。")
ch2 += p("4. 兩個版本在視覺效果上相似，但 Version 2（YUV）在高 k 值下色彩偏移較 Version 1（RGB）略少，因為 Version 2 僅銳化亮度而不改變色度。")

# ==================== Chapter 3 ====================
ch3 = ""
ch3 += p("本次作業透過 Keras 實作了兩種版本的 Unsharp Masking 影像銳化方法。在實作過程中，學習到以下幾點：")
ch3 += p("1. 了解如何使用 Keras 的 Functional API 建構影像處理網路，並以自訂 initializer 手動設定卷積核權重，不需透過訓練。")
ch3 += p("2. 認識 DepthwiseConv2D 與一般 Conv2D 的差異：DepthwiseConv2D 讓每個 channel 獨立運算，適用於需要分別處理各 channel 的場景。")
ch3 += p("3. 理解 1×1 Conv2D 可用於實現逐像素的線性變換（如色彩空間轉換），這是深度學習網路中常見的設計技巧。")
ch3 += p("4. 比較 RGB 直接銳化與 YUV 色彩空間銳化的差異，體會到在 YUV 空間中只處理亮度 channel 可有效避免色偏問題。")

# ==================== Do replacements ====================

# Chapter 1: replace from placeholder to before 結果 heading
old_ch1_start = '<w:p w:rsidR="004D3B93" w:rsidRPr="004D3B93" w:rsidRDefault="004D3B93" w:rsidP="004D3B93">'
old_ch1_end = '<w:p w:rsidR="00B972E9" w:rsidRPr="00B972E9" w:rsidRDefault="00B972E9" w:rsidP="00B972E9"/>'

idx_start = content.index(old_ch1_start)
idx_end = content.index(old_ch1_end) + len(old_ch1_end)
content = content[:idx_start] + ch1 + content[idx_end:]

# Chapter 2: replace placeholder
old_ch2_start = '<w:p w:rsidR="00065772" w:rsidRDefault="00002420" w:rsidP="00065772">'
old_ch2_end_marker = '<w:bookmarkEnd w:id="0"/>'
idx_start = content.index(old_ch2_start)
idx_end = content.index(old_ch2_end_marker) + len(old_ch2_end_marker)
idx_end = content.index('</w:p>', idx_end) + len('</w:p>')
content = content[:idx_start] + ch2 + content[idx_end:]

# Chapter 3: replace placeholder
old_ch3_marker = '<w:t>說明心得，例如完成甚麼，學到那些技巧。</w:t>'
idx_marker = content.index(old_ch3_marker)
p_start = content.rfind('<w:p ', 0, idx_marker)
p_end = content.index('</w:p>', idx_marker) + len('</w:p>')
content = content[:p_start] + ch3 + content[p_end:]

with open("unpacked_template/word/document.xml", "w", encoding="utf-8") as f:
    f.write(content)

print("document.xml updated successfully")
