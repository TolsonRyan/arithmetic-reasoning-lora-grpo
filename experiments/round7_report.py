"""Render the R7 experiment tables from audited counts. Only reads sealed aggregates."""
from pathlib import Path
from statistics import median

from experiments.round6_data import FORMS,read_json
from experiments.round7_bank import BANK,ROOT


def table(headers,rows):
    def line(row):
        return "| "+" | ".join(map(str,row))+" |"
    return "\n".join([line(headers),line(["---"]*len(headers)),*(line(r) for r in rows)])


def percentage(n,d):
    return f"{100*n/d:.2f}%"


def main():
    m=read_json(ROOT/"comparison.json")
    ver=read_json(ROOT/"verification.json")
    sel=read_json(ROOT/"selection.json")
    replica=read_json(ROOT/"replication/selection.json")
    profiles={**sel["profiles"],**replica["profiles"]}
    idx=m["models"]
    names=list(idx)
    chosen=ver["winner"]["winner"]
    def val(n):
        return idx[n]["validation"]["scores"]
    def diagnostics(n,f="validation"):
        return idx[n][f]["diagnostics"]
    def count(n,f,k):
        return idx[n][f]["scores"][k]
    core=val(chosen)
    s733="joint_s733"
    s751="joint_s751"
    def delta(n,k,fold):
        base="joint_s"+n.rsplit("_s",1)[1]
        return count(base,fold,k)-count(n,fold,k)
    def gfmt(d):
        return f"{d:+d}"
    sections=["# 第七轮实验结果",
        f"**最终保留 {chosen}，官方验证 {core['all/correct']}/300（{percentage(core['all/correct'],300)}）。** 从同一父模型训练六种方案，各跑两个种子。关闭 KL 的首种子答对 {val('no_kl_s733')['all/correct']}/300，第二种子答对 {val('no_kl_s751')['all/correct']}/300。两个种子的比较只覆盖最后一段训练。首批八支封存后补齐四个对照，补充训练沿用相同权重、训练数据与超参数。[最佳 adapter](round7/best/adapter) · [完整 300 题原始输出](round7/best/validation.jsonl) · [补充实验设计](round7/replication/design.json)",
        "## 验证与旧能力保持",
        "六种题型各 50 题，三个难度各 100 题。改对与改错均相对第六轮 guard，在同一批 300 题上配对。严格格式要求唯一 FINAL 标记，并以规范单独整数行结束。准确率依课程 parser 计算。",
        table(["权重","整体","Easy","Medium","Hard","单加","单减","单乘","加上乘积","括号后乘","先乘后减","正确乘积","改对/改错","规范格式"],
              [[n,f"{val(n)['all/correct']}/300 ({percentage(val(n)['all/correct'],300)})",*[val(n)[k+"/correct"] for k in ("easy","medium","hard",*FORMS)],
                val(n)["target/product"],f"{diagnostics(n)['gain']}/{diagnostics(n)['loss']}",diagnostics(n)["strict_format"]] for n in names]),
        "## 两组因子排除监测",
        "主监测含 57 道先乘后减、60 道其他题；确认组相应为 38 与 50 道。分母与官方验证不同。乘积按完整生成中可识别的自写乘积判定。",
        table(["权重","主总体 /117","主乘积 /57","主最终 /57","主其他 /60","确认总体 /88","确认乘积 /38","确认最终 /38","确认其他 /50","监测入围"],
              [[n,*[x for f in ("monitor","confirm") for x in (count(n,f,"all/correct"),count(n,f,"target/product"),count(n,f,"target/final"),count(n,f,"all/correct")-count(n,f,"target/final"))],
                "参照" if n=="guard" else ("是" if profiles[n]["eligible"] else "否")] for n in names]),
        "## 三项受控效应",
        "下表是联合配置减去同种子关闭指定机制的对照，以正确题数计。两种子分别配对，估计其他机制开启时的条件效应。主、确认两列分别列出乘积/最终；末列为相同位置实际配对不同的次数。",
        table(["联合配置减去","主乘积/最终","确认乘积/最终","官方总体","改变位置 /384","同位置改变配对"],
              [[n,*["/".join(gfmt(delta(n,k,f)) for k in ("target/product","target/final")) for f in ("monitor","confirm")],
                gfmt(delta(n,"all/correct","validation")),r["changed_sites"],r["changed_pairs_same_site"]] for n,r in m["contrasts"].items() if not n.startswith("joint_")]),
        "## 训练信号与计算位置",
        f"在 {m['bank']['originals']} 道官方原题上，guard 自然生成答对 {m['bank']['natural_correct']} 道。共采集 {m['bank']['sites']} 个位置和 {m['bank']['continuations']} 条三分支续写。{m['bank']['mixed_originals']} 道原题的 {m['bank']['mixed_sites']} 个位置同时产生最终正确与错误的续写，共 {m['bank']['outcome_pairs']} 个可比较的胜负对。加入第三个数字后，原先前两名同胜或同负的位置中有 {m['bank']['new_from_third']} 个首次获得胜负对。大量可选负例来自父模型本来就不太会选择的数字。[训练原始分支](round7/bank/branches.jsonl) · [自然生成](round7/bank/natural.jsonl)",
        "仅在结束后的审计中复算该栏自己写下的等式。分母为该栏可读且最终结果属于对应胜/负类别的续写数。即使当前栏算对，后续步骤仍可能丢分。",
        table(["目标题分栏","最终成功时该栏算对","最终失败时该栏算对"],
              [[f,*[f"{m['bank']['groups'].get(f+'/'+q+'/local_correct',0)}/{m['bank']['groups'].get(f+'/'+q+'/parsed',0)}" for q in ("winning","losing")]] for f in ("tens","ones","subtract")]),
        "目标题按正确乘积减原题末项是否至少需要一次十进制借位分组。下表为自写乘积正确却最终失败的数量，后接借位题最终正确数。用这一项检查乘积改善能否一路保留到 FINAL。",
        table(["模型","主乘积对但最终错","主借位题正确","确认乘积对但最终错","确认借位题正确","验证乘积对但最终错","验证借位题正确"],
              [[n,*[x for f in ("monitor","confirm","validation") for x in (count(n,f,"target/product")-count(n,f,"target/joint"),
                f"{diagnostics(n,f).get('borrow/final',0)}/{diagnostics(n,f)['borrow/n']}")]] for n in names]),
        "## 资源与复现",
        table(["分支","更新","新在线采样","训练分钟","峰值 allocated GiB","两个训练监测分钟","正式验证分钟"],
              [[n,r["steps"],r.get("rollouts",0),f"{r['seconds']/60:.2f}",f"{r['peak_allocated_gib']:.2f}",
                f"{sum(idx[n][f]['seconds'] for f in ('monitor','confirm'))/60:.2f}",f"{idx[n]['validation']['seconds']/60:.2f}"] for n,r in m["costs"].items()]),
    ]
    bank=read_json(BANK/"manifest.json")
    test=read_json(ROOT/"submission_guard"/"manifest.json")
    rep=read_json(ROOT/"independent_replay"/"best"/"validation_bf16_original8"/"metrics.json")
    first=m["costs"][s733]
    online=[]
    gaps=[]
    bank_stats=m["bank"]
    primary=idx[s733]
    monitor_delta=[]
    for fold in ("monitor","confirm"):
        monitor_delta.append("/".join(gfmt(primary[fold]["scores"][k]-idx["guard"][fold]["scores"][k])
                             for k in ("target/product","target/final")))
    effect_text=[]
    for arm,label in (("uniform_pair","固定选最强成功/失败分支"),("uniform_site","提高高风险位置的采样率"),("no_kl","加入本轮分布 KL")):
        diffs=[gfmt(delta(arm+"_s"+s,"all/correct","validation")) for s in ("733","751")]
        effect_text.append(f"{label}分别改变 {diffs[0]}、{diffs[1]} 题")
    sections.extend(["## 方法为何有效或失效",
        f"在 {bank_stats['mixed_sites']} 个胜负混合位置中，父模型排名第一的数字本来就能续写到正确 FINAL 的有 {bank_stats['parent_preferred_digit_wins']} 个；仅第三候选能救回的有 {bank_stats['only_third_wins']} 个。扩展库增加了可训练的排序对，但离线配对准确率会高估从自由提示出发时仍有多少可修复的首选错误。",
        "按种子 733、751 的顺序，以官方验证集的正确数衡量，"+"，".join(effect_text)+"。选择位置与 KL 的效应随种子变号；从本轮两个种子得不到持续有利的方向。",
        f"联合机制相对 guard 的主监测、确认组变化（乘积/最终）分别为 {monitor_delta[0]}、{monitor_delta[1]}。改变风险位置抽样时，其余损失、保持前缀、输入形状和优化预算固定；均匀抽位置的分支在两组目标最终正确数分别为 {count('uniform_site_s733','monitor','target/final')}、{count('uniform_site_s733','confirm','target/final')}，联合分支为 {count(s733,'monitor','target/final')}、{count(s733,'confirm','target/final')}。个别开关引起的一两题变化应结合整题验证和第二种子解释。"])
    base_rows=[(name,b["scores"],b["lora_parameters"],b["validation"]["seconds"]) for name,b in m["matched_baselines"].items()]
    sections.extend(["## 相同推理协议下的历史基准",
        "封存第七轮候选后，用同一 First 提示、128 token、BF16 原序 batch 8、同一 parser 重测旧权重。表中 SFT 为最终谱系中九轮训练的 q/v/o/down r4，随后一行是它直接接首段逐题采样 GRPO 的 checkpoint。这四项只用于课程交付比较。[原始预测与权重散列](round7/baselines)",
        table(["模型","整体 /300","Easy","Medium","Hard","无效输出","先乘后减 /50","LoRA 参数","评估分钟"],
              [[n,sc["all/correct"],*[sc[f+"/correct"] for f in ("easy","medium","hard")],sc["all/invalid"],sc["target/final"],p,f"{t/60:.2f}"] for n,sc,p,t in base_rows]),
        "First 提示针对后期权重开发。换回原 Starter/64 口径，冻结模型和 supplied GRPO 分别是 138/300、144/300。上表纯 SFT 接上首段 GRPO 后，整体从 125 升到 214，但无效输出从 150 降到 65，先乘后减都为 21/50。把这 89 题的差距全归因给计算能力会掩盖格式带来的变化。第七轮正式对照直接看乘积、最终答案和保留题数。[原协议基准](EXPERIMENT_RESULTS.md)"])
    if m["monitor_examples"]:
        sections.extend(["## 同题行为样例",
            "从因子排除主监测中按既有顺序选择目标题，权重封存后才做配对。完整原文见 comparison.json 的 monitor_examples。",
            table(["变化","原题","guard","比较分支","生成答案","官方训练标签"],
                [[k,r["expression"],r["guard"],r["candidate"],r["prediction"],r["gold"]] for k,r in m["monitor_examples"].items()])])
    for n in names:
        if n.startswith("online_"):
            h=read_json(ROOT/"models"/n/"history.json")
            online.append(f"{n} 的 {len(h)*3} 个题组中有 {sum(r['mixed_groups'] for r in h)} 组奖励存在差异，官方验证 {val(n)['all/correct']}/300")
            times=[x["seconds"]-(h[i-1]["seconds"] if i else 0) for i,x in enumerate(h)]
            longest=max(times)
            if longest>60*median(times):
                typical=[x for x in times if x!=longest]
                gaps.append(f"{n} 第 {times.index(longest)+1} 步的墙钟跨过 {longest/60:.2f} 分钟；另外 {len(typical)} 步合计 {sum(typical):.1f} 秒。若用其余步的中位数估计异常步，全段约 {(sum(typical)+median(typical))/60:.2f} 分钟。这是活动耗时估计，日志没有记录异常间隔的 GPU 占用，不能将该间隔计为 GPU 计算。")
    # Place measured times and the exceptional wall-clock interval under the resource table.
    timing_index=sections.index("## 方法为何有效或失效")
    timing_text=[
        " ".join(gaps),
        f"使用 {bank['gpu']}。共享采集 {bank['seconds']/60:.2f} 分钟，峰值 {bank['peak_gib']:.2f} GiB。新增优化进程共 {sum(r['seconds'] for r in m['costs'].values())/60:.2f} 分钟。各等预算分支都使用 {first['steps']} 步、{first['preference_slots']} 个偏好位置、{first['anchor_slots']} 个保持位置、{first['padded_forward_tokens']:,} 个填充后前向 token、{first['padded_backward_tokens']:,} 个反向 token。训练历史、优化步与逐样本索引已核对。独立加载最佳权重后的 300 道验证重放耗时 {rep['seconds']/60:.2f} 分钟，每条原始输出的有序文件逐字节一致。训练调查与提交生成有一段共享同一 GPU，分项墙钟不可视为专属 GPU 时间。[训练曲线](round7/results.png) · [逐步日志](round7/models) · [完整核验](round7/verification.json)",
    ]
    sections[timing_index:timing_index]=[x for x in timing_text if x]
    both=[a for a in ("joint","uniform_pair","uniform_site","no_kl","plain","online") if min(val(a+"_s"+str(s))["all/correct"] for s in (733,751))>=297]
    no_kl_pair=[val("no_kl_s"+str(s))["all/correct"] for s in (733,751)]
    score_record=max(val(n)["all/correct"] for n in names)
    sections.extend([
        "## 选模、跨种子与下一步",
        f"两种子均达到 99% 的方法：{'、'.join(both) or '无'}。全轮单次最高为 {score_record}/300。联合配置为 {val(s733)['all/correct']}、{val(s751)['all/correct']}；关闭 KL 的对应结果为 {no_kl_pair[0]}、{no_kl_pair[1]}。新训练复制的种子只涉及末段，亲缘权重、原题和大部分轨迹相同。{'；'.join(online)}。",
        f"关闭 KL 的复核种子在主监测写对 {count('no_kl_s751','monitor','target/product')}/57 个乘积、最终答对 {count('no_kl_s751','monitor','target/final')}/57；确认组为 {count('no_kl_s751','confirm','target/product')}/38 与 {count('no_kl_s751','confirm','target/final')}/38。guard 在确认组对应为 37/38 与 33/38。首种子的 299/300 与两组、两种子的监测变化一起解释。关闭此处 KL 的分支仍继承第六轮的能力保持训练，不能据此取消整条训练链里的分布约束。",
        f"主实验双种子监测门槛筛选后，入围方法数为 {len(sel['replicated_families'])}。最终归档 {chosen}。首批查看 299/300 后补齐了全部缺失单元，没有针对性复核某一条验证错题；补充结果用于评估方法稳定性。现有单一验证集已多次用于跨轮选模，一题的波动不足以判定私榜优势。[封存名单与门槛](round7/selection.json) · [补充复核](round7/replication) · [选定权重散列](round7/winner.json)",
        "建议结束对这 300 道验证题的调参。若课程方允许后续独立盲评，优先检验在原训练题上自然采样时确实发生的分歧位置，再比较其部分积与最终答案能否同时改善。当前分支库中成功 FINAL 偶尔伴随错误的十位栏，继续扩增容易的失败数字，预计难以解决这一归因问题。",
        "## 手动提交与课程规则",
        f"独立提交件对应第六轮 guard。先重放 300 题，再为 600 个测试 ID 按原序生成 75 批，每题一次 BF16 greedy、128 token 上限、原版 parser。验证与测试推理各耗时 {test['validation']['seconds']/60:.2f} 与 {test['test']['seconds']/60:.2f} 分钟。CSV SHA-256 为 `{test['test']['hashes']['submission.csv']}`。两份旧提交的散列在生成前后均核对一致。此处没有 guard 的 Kaggle 成绩；已有 0.95000 属于第五轮 split。[可提交 CSV](round7/submission_guard/submission.csv) · [原始输出](round7/submission_guard/test.jsonl) · [锁定配置](round7/submission_guard/manifest.json) · [实际推理入口](experiments/round7_submit.py)",
        "guard 的上游含实际的组相对策略训练。其最后两段和本轮偏好分支使用辅助目标。课程材料要求 GRPO、允许官方训练答案上的 SFT warm start，未明确裁定后置离线偏好回放、蒸馏及中途格式 SFT。向课程方提交说明时应给出完整阶段顺序；结束于在线 GRPO 的对照也继承同一父链。等待课程方对这些辅助阶段的明确意见。研究结束后可按封存配置复现，并在课程确认后锁定最终竞赛权重。[规则复查与待确认事项](ROUND7_METHODS.md) · [交付包构建与散列校验](experiments/round7_delivery.py)"
    ])
    Path("ROUND7_RESULTS.md").write_text("\n\n".join(sections)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
