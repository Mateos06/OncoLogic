"""Render the assignment frame using the notebook's frozen predictions."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np


def make_poster(results, final, errors, threshold, data, paired):
    model, rule = results.loc[final], results.loc["one-column rule"]
    fig = plt.figure(figsize=(16, 9), facecolor="#efeeeb")
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.axis("off")

    def panel(x, y, w, h, color="white"):
        canvas.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.002,rounding_size=0.009",
                                        facecolor=color,edgecolor="#cbc9c6",linewidth=1))

    def label(x,y,message,size=15,color="#29292b",bold=False):
        canvas.text(x,y,message,fontsize=size,color=color,va="top",
                    fontweight="bold" if bold else "normal",linespacing=1.35)

    panel(.02,.80,.96,.18,"#29292b")
    gain = int(model.TP-rule.TP)
    label(.04,.95,f"Logistic regression caught {gain} more malignant tumours than the perimeter rule.",24,"white",True)
    label(.04,.86,"Team C / Group 3   ·   [Team member names]   ·   Breast Cancer Wisconsin (Diagnostic)   ·   2 December 2026",15,"white")
    for y,title,body in [
        (.615,"THE QUESTION","Can we catch more malignant\ntumours while retaining precision?"),
        (.43,"THE DATA",f"{len(data)} tumours · {data.shape[1]-1} measurements\n{data.malignant.sum()} malignant / {(data.malignant==0).sum()} benign\nSource: UCI / scikit-learn"),
        (.245,"THE APPROACH","Split → Baselines → Models\n→ CV → Threshold → Test")]:
        panel(.02,y,.29,.17)
        label(.033,y+.152,title,13,bold=True)
        label(.033,y+.107,body,14)
    panel(.325,.245,.34,.54,"#ae253d")
    def ci(row,m):
        return f"{row[m+' low']:.1%}–{row[m+' high']:.1%}"
    label(.345,.75,"MAIN RESULT   /   MALIGNANT RECALL",14,"white",True)
    label(.34,.69,f"{model.recall:.1%}",54,"white",True)
    label(.345,.57,f"95% bootstrap interval  {ci(model,'recall')}",15,"white")
    label(.345,.49,f"Perimeter rule  {rule.recall:.1%}\n95% interval  {ci(rule,'recall')}",17,"white")
    label(.345,.37,f"Final precision  {model.precision:.1%}\n95% interval  {ci(model,'precision')}",16,"white")
    panel(.68,.245,.30,.54)
    label(.695,.75,"ONE KEY FIGURE",13,bold=True)
    ax=fig.add_axes([.756,.35,.17,.30])
    cm=np.array([[model.TN,model.FP],[model.FN,model.TP]])
    ax.imshow(cm,cmap="PuRd",vmin=0)
    for (i,j),v in np.ndenumerate(cm):
        ax.text(j,i,str(int(v)),ha="center",va="center",fontsize=22,color="white" if v>35 else "#282828")
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Benign","Malignant"],yticklabels=["Benign","Malignant"],xlabel="Predicted class",ylabel="Actual class",title=f"Test set · threshold {threshold:.2f}")
    ax.grid(False)
    missed=errors[errors.truth==1].iloc[0]
    for x,title,body in [
        (.02,"WHERE IT FAILS",f"Missed row {missed.name}: worst radius {missed['worst radius']:.1f},\nworst texture {missed['worst texture']:.1f}. Its score of\n{missed.prob_malignant:.2f} fell below the cutoff."),
        (.345,"WHAT DID NOT WORK",f"Lowering the cutoff increased training\nrecall. On test it added {int(model.FP-results.iloc[-2].FP)} false alarms\nand caught no additional malignancies."),
        (.67,"TAKEAWAY",f"{gain} fewer misses cost {int(model.FP-rule.FP)} extra false alarms.\nThe holdout was previously explored.\nIndependent validation is still needed.")]:
        panel(x,.025,.31,.20)
        label(x+.013,.20,title,13,bold=True)
        label(x+.013,.15,body,13)
    fig.savefig("poster.pdf")
    plt.close(fig)
