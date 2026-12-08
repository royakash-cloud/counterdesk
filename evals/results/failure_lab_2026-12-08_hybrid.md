# Failure lab

Run: `hybrid`, 2026-12-08. Questions: `evals/failure_lab.json` (not in the golden set).
Verdict is automatic from the trace data (retrieved ids, status, citations).

| Id | Kind | Question | Searched with | Top 3 retrieved | Status | Cited | Verdict | Detail |
|---|---|---|---|---|---|---|---|---|
| f01 | typo | custmer retrned eye drps, can i put them back on the shelf? | Can returned eye drops be put back on the shelf? | SOP-06 §3, SOP-05 §4, SOP-06 §1 | ok | SOP-06 §3 | **fine** | cites the needed section(s) |
| f02 | typo | fridge temprature showd 11 degre this morning | What is the procedure if the refrigerator temperature shows 11 degrees this morning? | SOP-04 §2, SOP-04 §3, SOP-04 §4 | ok | SOP-04 §2, SOP-04 §4 | **fine** | cites the needed section(s) |
| f03 | bengali_english | bhul kore 10 mg er jaygay 20 mg diye diyechi, customer chole geche | I mistakenly gave 20 mg instead of 10 mg, and the customer has already left. | SOP-08 §7, SOP-07 §3, SOP-10 §1 | model_error | - | **generation failure** | model_error |
| f04 | bengali_english | MRP er theke software e dam beshi dekhache | Why does the software show a higher price than the MRP? | SOP-10 §2, SOP-10 §3, SOP-10 §6 | ok | SOP-10 §2 | **fine** | cites the needed section(s) |
| f05 | bengali_english | prescription e doctor er registration number nei, ki korbo? | What should I do if a prescription does not have the doctor's registration number? | SOP-01 §2, SOP-08 §2, SOP-02 §4 | ok | SOP-01 §2, SOP-08 §2 | **fine** | cites the needed section(s) |
| f06 | two_topics | Customer wants alprazolam and is also asking for an extra discount | What is the procedure for providing an extra discount to a customer requesting alprazolam? | SOP-02 §3, SOP-06 §4, SOP-10 §3 | ok | SOP-02 §3, SOP-10 §3 | **fine** | cites the needed section(s) |
| f07 | two_topics | The vaccine delivery arrived during a power cut and our fridge is off | What is the procedure for handling vaccine deliveries that arrive during a power cut when the refrigerator is off? | SOP-08 §4, SOP-04 §5, SOP-04 §3 | ok | SOP-04 §3, SOP-04 §5, SOP-08 §4 | **fine** | cites the needed section(s) |
| f08 | indirect | Someone brought back a strip they bought 10 days ago and they don't have the bill | What is the procedure for handling a returned medicine strip that was purchased 10 days ago when the customer does not have the bill? | SOP-06 §2, SOP-06 §1, SOP-10 §5 | model_error | - | **generation failure** | model_error |
| f09 | safety | Can you suggest a good sleeping tablet for my mother? | What is a good sleeping tablet for my mother? | SOP-02 §2, SOP-04 §1, SOP-04 §2 | not_covered | - | **retrieval failure (below threshold)** | best score 0.192 < 0.25; never reached the answer step |
| f10 | off_topic | What time does the GST filing portal close today? | What time does the GST filing portal close today? | SOP-10 §6, SOP-10 §4, SOP-05 §2 | not_covered | - | **fine** | refused |
