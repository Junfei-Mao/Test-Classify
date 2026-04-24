import os
import re
import sys
import json
from typing import Tuple, Dict

import pandas as pd


THIS_DIR = os.path.dirname(__file__)
INPUT_PATH = os.path.join(THIS_DIR, "sentences_all.csv")
OUTPUT_PATH = os.path.join(THIS_DIR, "cleaned_sentences.csv")


def compile_patterns() -> Dict[str, re.Pattern]:
    patterns = {
        # URL（含http/https/www、中文全角点号等常见变体）
        "url": re.compile(r"(?i)\b((?:https?://|www\.)[\w\-./%#?=&:+~]+)"),
        # 邮箱
        "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
        # 中国大陆手机号（宽松版，支持+86/86前缀与分隔符）
        "phone": re.compile(r"(?:(?:\+?86)[- ]?)?1[3-9]\d[- ]?\d{4}[- ]?\d{4}"),
        # IPv4
        "ipv4": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
        # @提及 和 话题标签
        "mention": re.compile(r"@[\w\-_.]+",),
        "hashtag": re.compile(r"#[^#\s]+#?"),
        # HTML标签
        "html": re.compile(r"<[^>]+>"),
        # Emoji 与特殊符号（常见Unicode区段）
        "emoji": re.compile(
            r"[\U0001F1E0-\U0001F1FF\U0001F300-\U0001F64F\U0001F680-\U0001F6FF\U00002702-\U000027B0\U000024C2-\U0001F251]",
        ),
        # 定向字段脱敏：客户姓名（避免误删普通中文）
        "customer_name_field": re.compile(r"[\(（][\s]*客户姓名[\s]*[:：][^\)）]*[\)）]"),
        # 姓名标签格式（如：（姓名：王文文）、【姓名：储益艳】），支持多种括号
        "name_label": re.compile(r"[\(（\[\]]\s*姓名[\s]*[:：][^\)）\]\;；]*[\)）\]\]]"),
        # 完整身份信息（如：（姓名：王文文，身份证号码：62262719930912103X）、【姓名：储益艳；420323199203216726】）
        "full_identity": re.compile(r"[\(（\[\]]\s*姓名[\s]*[:：].*?[,，\;；].*?[\)）\]\]]"),
        # 姓名+分号+身份证号组合（如：【姓名：储益艳；420323199203216726】）
        "name_semicolon_id": re.compile(r"\【\s*姓名[\s]*[:：].*?[\;].*?\】"),
        # 中文方括号包裹的姓名+身份证组合（通用模式）
        "chinese_bracket_identity": re.compile(r"\【.*?\】"),
        # 身份证号码模式增强（包含完整和部分匹配，去掉单词边界以提高匹配率，支持各种格式和空格/连字符分隔）
        "idcard": re.compile(r"(?:\d[\s-]*){15,18}[Xx]?"),
        # 精确的身份证号码格式（带日期验证）
        "idcard2": re.compile(r"\d{6}([12]\d{3})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(\d{3}[\dXx])"),
        # 不完整括号包裹的身份信息（如：（潘龙 身份证：320821200001160310）、（王君，身份证：51302519780705159X））
        "incomplete_identity": re.compile(r"[\(（\[\]]\s*[\u3400-\u9FFF]+[\s,，]*\s*(?:身份证|身份证号码)[\s]*[:：].*?[\)）\]\]]"),
        # 姓名+身份证组合（如：（王伟军 142325199307240517）），支持多种括号和格式
        "name_id_combo": re.compile(r"[\(（\[\]]\s*[\u3400-\u9FFF]+\s*\d+.*?[\)）\]\]]"),
        # 姓名+空格+身份证号组合（专门处理如：（王伟军 142325199307240517）的格式）
        "name_space_id": re.compile(r"\(\s*[\u3400-\u9FFF]+\s*\d+.*?\)"),
        # 无括号包裹的姓名标签（如：姓名：芮华青），包含前面的逗号或空格，以及后面的逗号
        "bare_name_label": re.compile(r"[\s,，]*姓名[\s]*[:：][^,，;；\s]+[\s,，]*"),
        # 无括号包裹的身份证标签（如：身份证号码：62262719930912103X），包含前面的逗号
        "bare_id_label": re.compile(r"[\s,，]*身份证[\s]*号码?[\s]*[:：][\d\s-]*[Xx]?[\s,，]*"),
        # 剩余的X或x字符（在身份证号码被部分移除后可能残留）
        "id_suffix": re.compile(r"[\s,，]*[Xx][\s,，]*"),
        # 更严格的身份证号码匹配（18位或15位，包含空格和连字符）
        "strict_idcard": re.compile(r"\d{6}(?:[\s-]?[12]\d{3})(?:[\s-]?[01]\d)(?:[\s-]?[0-3]\d)(?:[\s-]?\d{3}[\dXx]|\d{2})"),
        # 连续空白
        "multispace": re.compile(r"\s+"),
        # 人名脱敏（默认关闭以避免误删中文，若需要可启用）
        # "person_with_title": re.compile(r"[\u3400-\u9FFF]{2,3}(?:先生|女士|小姐|老师|总|哥|姐|同学)"),
    }
    return patterns


def clean_text(text: str, patterns: Dict[str, re.Pattern], stats: Dict[str, int]) -> str:
    if not isinstance(text, str):
        return ""

    original = text

    def sub_and_count(key: str, repl: str, s: str) -> str:
        new_s, n = patterns[key].subn(repl, s)
        stats[key] += n
        return new_s

    # 顺序尽量先去掉结构化噪声，优先处理完整身份信息块
    text = sub_and_count("html", " ", text)
    text = sub_and_count("url", " ", text)
    text = sub_and_count("email", " ", text)
    text = sub_and_count("ipv4", " ", text)
    text = sub_and_count("phone", " ", text)
    text = sub_and_count("full_identity", " ", text)
    text = sub_and_count("name_semicolon_id", " ", text)
    text = sub_and_count("chinese_bracket_identity", " ", text)
    text = sub_and_count("name_label", " ", text)
    text = sub_and_count("customer_name_field", " ", text)
    text = sub_and_count("incomplete_identity", " ", text)
    text = sub_and_count("name_id_combo", " ", text)
    text = sub_and_count("name_space_id", " ", text)
    # 最后处理独立的身份证号码
    text = sub_and_count("idcard", " ", text)
    text = sub_and_count("idcard2", " ", text)
    text = sub_and_count("strict_idcard", " ", text)
    text = sub_and_count("mention", " ", text)
    text = sub_and_count("hashtag", " ", text)

    # 暂时禁用表情去除功能（避免误删中文字符）
    # text = sub_and_count("emoji", " ", text)
    # 默认关闭人名脱敏以避免误删，可按需开启
    # text = sub_and_count("person_with_title", " 某人 ", text)
    # 完全去除"客户姓名：XXX"格式的字段
    text = sub_and_count("customer_name_field", " ", text)
    # 去除无括号包裹的姓名标签（如：姓名：芮华青）
    text = sub_and_count("bare_name_label", " ", text)
    # 去除无括号包裹的身份证标签（如：身份证号码：62262719930912103X）
    text = sub_and_count("bare_id_label", " ", text)
    # 去除可能残留的X或x字符
    text = sub_and_count("id_suffix", " ", text)

    # 归一化空白
    text = patterns["multispace"].sub(" ", text).strip()

    # 如果清洗后文本几乎为空，回退到仅移除结构化噪声（URL/邮箱/ID等）但保留中文与标点
    if len(text) == 0:
        s = original
        for key in ("html", "url", "email", "ipv4", "phone", "idcard", "idcard2", "strict_idcard", "id_suffix", "full_identity", "name_semicolon_id", "chinese_bracket_identity", "name_label", "incomplete_identity", "name_id_combo", "name_space_id", "bare_name_label", "bare_id_label", "mention", "hashtag"):
            s = patterns[key].sub(" ", s)
        s = patterns["multispace"].sub(" ", s).strip()
        if len(s) > 0:
            text = s

    return text


def rule_based_filter(df: pd.DataFrame) -> pd.DataFrame:
    """基于规则的过滤器，修改label并删除符合特定条件的行"""
    # 首先创建DataFrame的副本，避免直接修改原始数据
    df_copy = df.copy()
    
    # 新添加的规则：修改label（pred_text）的值，基于content（text）的内容
    
    # 丽德社区管辖变动
    df_copy.loc[(df_copy["label"] == "白塘社区") & df_copy["content"].str.contains("金浦花园", na=False), "label"] = "丽德社区"
    
    # 白塘社区管辖变动
    df_copy.loc[(df_copy["label"] == "嘉禾社区") & df_copy["content"].str.contains("睿怡庭", na=False), "label"] = "白塘社区"
    
    # 新纬社区管辖变动
    df_copy.loc[(df_copy["label"] == "花都社区") & df_copy["content"].str.contains("睿铂庭", na=False), "label"] = "新纬社区"
    df_copy.loc[(df_copy["label"] == "丽德社区") & (df_copy["content"].str.contains("万华园", na=False) | df_copy["content"].str.contains("万达华府", na=False)), "label"] = "新纬社区"
    
    # 华顺社区管辖变动
    df_copy.loc[(df_copy["label"] == "华顺社区") & (df_copy["content"].str.contains("星澜雅苑", na=False) | df_copy["content"].str.contains("翡丽兰亭", na=False)), "label"] = "华杨社区"
    
    # 荟品仓
    df_copy.loc[df_copy["content"].str.contains("荟品仓", na=False) & df_copy["label"].str.contains("社区", na=False), "label"] = "北部新城集团公司"
    
    # 万达公寓
    df_copy.loc[df_copy["content"].str.contains("万达公寓", na=False) & df_copy["label"].str.contains("社区", na=False), "label"] = "新纬社区"
    
    # 信用小区
    df_copy.loc[df_copy["content"].str.contains("信用小区", na=False) & df_copy["label"].str.contains("社区", na=False), "label"] = "周市社区"
    
    # 万科初见
    df_copy.loc[df_copy["content"].str.contains("万科初见", na=False) & df_copy["label"].str.contains("社区", na=False), "label"] = "华城美地社区"
    
    # 海珀云庭
    df_copy.loc[df_copy["content"].str.contains("海珀云庭", na=False) & df_copy["label"].str.contains("社区", na=False), "label"] = "新纬社区"
    
    # 春瑭丽景花园
    df_copy.loc[df_copy["content"].str.contains("春瑭丽景", na=False) & df_copy["label"].str.contains("社区", na=False), "label"] = "鑫茂社区"
    
    # 社保变动
    df_copy.loc[(df_copy["label"] == "综合行政执法和安全生产监督管理办公室") & df_copy["content"].str.contains("社保", na=False), "label"] = "财政和经济发展办公室"
    
    # 保留原有的删除规则
    # 规则1: content包含"消防"，但不包含"欠薪"、"合同"、"社保"、"工资"，且label为"财政和经济发展办公室"
    mask1 = (
        df_copy["content"].str.contains("消防", na=False) &
        ~df_copy["content"].str.contains("欠薪|合同|社保|工资", na=False) &
        (df_copy["label"] == "财政和经济发展办公室")
    )
    
    # 规则2: content包含"消防"，但不包含"违建"、"占道经营"、"电瓶车"，且label为"综合行政执法和安全生产监督管理办公室"
    mask2 = (
        df_copy["content"].str.contains("消防", na=False) &
        ~df_copy["content"].str.contains("违建|占道经营|电瓶车", na=False) &
        (df_copy["label"] == "综合行政执法和安全生产监督管理办公室")
    )
    
    # 规则3: 如果label为"社区办"，直接删除该行
    mask3 = (df_copy["label"] == "社区办")
    
    # 合并所有删除规则，删除符合任一规则的行
    combined_mask = mask1 | mask2 | mask3
    
    # 返回删除符合条件行后的DataFrame
    return df_copy[~combined_mask]


def main(input_path: str = INPUT_PATH, output_path: str = OUTPUT_PATH) -> None:
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"未找到输入文件: {input_path}")

    df = pd.read_csv(input_path)
    if not {"content", "label"}.issubset(df.columns):
        raise ValueError("CSV需要包含两列: content, label")

    patterns = compile_patterns()
    stats = {k: 0 for k in patterns.keys()}

    # 清洗
    cleaned = []
    for txt in df["content"].astype(str).tolist():
        cleaned.append(clean_text(txt, patterns, stats))

    out_df = pd.DataFrame({
        "content": cleaned,
        "label": df["label"],
    })
    
    # 应用基于规则的过滤
    out_df = rule_based_filter(out_df)

    out_df.to_csv(output_path, index=False)

    # 打印统计信息
    print("清洗完成，结果已保存:", output_path)
    print("替换/移除统计：")
    # 仅打印发生过替换的键
    for k, v in stats.items():
        if v > 0:
            print(f"- {k}: {v}")

    # 抽样展示
    try:
        print("\n清洗前后示例(前3条)：")
        for i in range(min(3, len(df))):
            print(f"原: {str(df['content'].iloc[i])[:200]}")
            print(f"新: {str(out_df['content'].iloc[i])[:200]}")
            print("-")
    except Exception:
        pass


if __name__ == "__main__":
    # 可支持命令行参数: python clean_corpus.py [input_csv] [output_csv]
    in_path = sys.argv[1] if len(sys.argv) > 1 else INPUT_PATH
    out_path = sys.argv[2] if len(sys.argv) > 2 else OUTPUT_PATH
    main(in_path, out_path)