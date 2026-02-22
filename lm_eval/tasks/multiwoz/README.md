# MultiWOZ 2.2

### Dataset

[MultiWOZ 2.2](https://huggingface.co/datasets/pfb30/multi_woz_v22) is a multi-domain Wizard-of-Oz dialogue dataset with belief state annotations. It supports two evaluation modes:

- **Intent State Tracking (DST)**: Predict the user's belief state (intent and slot values) given the dialogue history.
- **Generative Dialogue Modeling**: Generate the system response given the prior conversation.

### Tasks

| Task | Description |
|------|-------------|
| `multiwoz_dst` | Dialogue state tracking: predict belief state as JSON. Metrics: joint_goal_accuracy, exact_match. |
| `multiwoz_generation` | Generate system utterances. Metrics: bleu, rougeL. |

### Citation

```
@inproceedings{zang2020multiwoz,
  title={MultiWOZ 2.2: A Dialogue Dataset with Additional Annotation Corrections and State Tracking Baselines},
  author={Zang, Xiaoxue and Rastogi, Abhinav and Sunkara, Srinivas and Gupta, Raghav and Zhang, Jianguo and Chen, Jindong},
  booktitle={Proceedings of the 2nd Workshop on Natural Language Processing for Conversational AI, ACL 2020},
  pages={109--117},
  year={2020}
}
```
