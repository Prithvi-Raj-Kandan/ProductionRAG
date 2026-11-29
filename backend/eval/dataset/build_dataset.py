import json
import os
CPA="Consumer_Protection_Act_2019.pdf"; RTI="RTI_Act_2005.pdf"; DP="DPDP_Act_2023.pdf"
R="I couldn't find that in the uploaded documents."
def q(id,cat,question,gt,gold,history=None,notes=""):
    return dict(id=id,category=cat,question=question,history=history or [],ground_truth=gt,
                gold=[{"file":f,"pages":p} for f,p in gold],notes=notes)
D=[
# ---- factual (single page) ----
q("cpa_consumer_def","factual","How does the Consumer Protection Act, 2019 define a consumer?",
  "A consumer is any person who buys goods, or hires or avails of services, for a consideration that has been paid or promised, partly paid and partly promised, or under a system of deferred payment. It includes any user of the goods or beneficiary of the services (other than the buyer) when used with the buyer's approval. It excludes a person who obtains goods for resale or any commercial purpose, or avails services for any commercial purpose; commercial purpose does not include goods used exclusively to earn a livelihood by self-employment.",
  [(CPA,[3])]),
q("cpa_ecommerce","factual","What does 'e-commerce' mean under the Consumer Protection Act, 2019?",
  "E-commerce means buying or selling of goods or services, including digital products, over a digital or electronic network.",
  [(CPA,[4])]),
q("cpa_district_limit","factual","Up to what value of goods or services can a District Commission entertain consumer complaints?",
  "The District Commission can entertain complaints where the value of the goods or services paid as consideration does not exceed one crore rupees, though the Central Government may prescribe another value.",
  [(CPA,[17])]),
q("cpa_state_limit","factual","What is the pecuniary jurisdiction of the State Commission for consumer complaints?",
  "The State Commission entertains complaints where the value of goods or services paid as consideration exceeds one crore rupees but does not exceed ten crore rupees (the Central Government may prescribe another value), and complaints against unfair contracts where the value does not exceed ten crore rupees. It also hears appeals against District Commission orders within the State.",
  [(CPA,[23])]),
q("cpa_limitation","factual","Within what time limit must a consumer complaint be filed?",
  "A complaint must be filed within two years from the date on which the cause of action arose. A complaint may be entertained after that period if the complainant satisfies the Commission that there was sufficient cause for the delay.",
  [(CPA,[28])]),
q("cpa_appeal_district","factual","Within how many days can a person appeal an order of the District Commission?",
  "An appeal against a District Commission order lies to the State Commission within forty-five days from the date of the order; the State Commission may entertain it later if there was sufficient cause for the delay.",
  [(CPA,[22])]),
q("cpa_appeal_state","factual","What is the time limit to appeal a State Commission order to the National Commission?",
  "An appeal against a State Commission order (in its original jurisdiction) lies to the National Commission within thirty days from the date of the order; the National Commission will not entertain it after thirty days unless there was sufficient cause.",
  [(CPA,[24])]),
q("cpa_misleading_ad","factual","What is the punishment for a manufacturer or service provider who causes a false or misleading advertisement?",
  "Imprisonment for a term which may extend to two years and a fine which may extend to ten lakh rupees; for every subsequent offence, imprisonment up to five years and a fine up to fifty lakh rupees.",
  [(CPA,[33])]),
q("cpa_ccpa_endorser","factual","What penalty can the Central Authority impose on an endorser of a false or misleading advertisement?",
  "The Central Authority may impose on a manufacturer or endorser a penalty which may extend to ten lakh rupees, and for every subsequent contravention a penalty which may extend to fifty lakh rupees.",
  [(CPA,[14])]),
q("cpa_product_liability","factual","When is a product manufacturer liable in a product liability action?",
  "A product manufacturer is liable if the product contains a manufacturing defect, is defective in design, deviates from manufacturing specifications, does not conform to the express warranty, or fails to contain adequate instructions of correct usage or warnings about improper or incorrect usage.",
  [(CPA,[31])]),
q("cpa_mediation","factual","Within how many days must parties consent in writing to mediation when the District Commission suggests a settlement?",
  "The parties must give their consent in writing within five days, and the District Commission must refer the matter to mediation within five days of receiving that consent.",
  [(CPA,[18])]),
q("rti_30_days","factual","Within how many days must a Public Information Officer respond to an RTI request?",
  "The Public Information Officer must, as expeditiously as possible and in any case within thirty days of receipt of the request, either provide the information on payment of the prescribed fee or reject the request for reasons in sections 8 and 9.",
  [(RTI,[7])]),
q("rti_bpl_fee","factual","Do people below the poverty line have to pay RTI fees?",
  "No. The prescribed fees must be reasonable and no fee shall be charged from persons who are below the poverty line as determined by the appropriate Government.",
  [(RTI,[8])]),
q("rti_cic_age","factual","Up to what age can the Chief Information Commissioner hold office?",
  "The Chief Information Commissioner cannot hold office after attaining the age of sixty-five years, holds office for the term prescribed by the Central Government, and is not eligible for reappointment.",
  [(RTI,[11])]),
q("rti_20_years","factual","What does the RTI Act say about information relating to events that happened twenty years ago?",
  "Subject to clauses (a), (c) and (i) of section 8(1), information relating to any occurrence, event or matter that took place twenty years before the date of the request shall be provided to any person making a request under section 6.",
  [(RTI,[9])]),
q("rti_first_appeal","factual","To whom and within how many days can a first appeal be filed under the RTI Act?",
  "A first appeal can be filed within thirty days from the expiry of the response period or from receipt of the decision, to an officer senior in rank to the Public Information Officer in the same public authority; it can be admitted later if there was sufficient cause.",
  [(RTI,[15])]),
q("rti_selection_committee","factual","Who is on the committee that recommends the appointment of the Chief Information Commissioner?",
  "The President appoints on the recommendation of a committee of the Prime Minister (Chairperson), the Leader of Opposition in the Lok Sabha, and a Union Cabinet Minister nominated by the Prime Minister. If no Leader of Opposition is recognised, the leader of the single largest opposition group is deemed to be the Leader of Opposition.",
  [(RTI,[10])]),
q("rti_intelligence","factual","Does the RTI Act apply to intelligence and security organisations?",
  "No. The Act does not apply to the intelligence and security organisations specified in the Second Schedule, or to information furnished by them to the Government, except that information pertaining to allegations of corruption and human rights violations is not excluded.",
  [(RTI,[17])]),
q("dpdp_fiduciary","factual","What is a Data Fiduciary under the DPDP Act?",
  "A Data Fiduciary is any person who alone or in conjunction with other persons determines the purpose and means of processing of personal data.",
  [(DP,[2])]),
q("dpdp_withdraw","factual","Can a Data Principal withdraw consent under the DPDP Act, and how easily?",
  "Yes. Where consent is the basis of processing, the Data Principal may withdraw consent at any time, with the ease of withdrawal comparable to the ease with which consent was given. The consequences of withdrawal are borne by the Data Principal, and withdrawal does not affect the legality of processing done before it.",
  [(DP,[5])]),
q("dpdp_security_penalty","factual","What is the maximum penalty for failing to take reasonable security safeguards to prevent a personal data breach?",
  "The penalty may extend to two hundred and fifty crore rupees.",
  [(DP,[21])]),
q("dpdp_appeal","factual","Within what period must an appeal against an order of the Data Protection Board be filed?",
  "An appeal lies to the Appellate Tribunal and must be filed within sixty days from receipt of the order or direction, in the prescribed form with the prescribed fee; the Tribunal may entertain it later if there was sufficient cause.",
  [(DP,[15])]),
# ---- multi-page ----
q("rti_penalty","multi-page","What penalty can the Information Commission impose on a PIO for delaying information without reasonable cause?",
  "The Commission shall impose a penalty of two hundred and fifty rupees for each day until the application is received or information is furnished, but the total penalty shall not exceed twenty-five thousand rupees. The officer must be given a reasonable opportunity of being heard, and the burden of proving that he acted reasonably and diligently is on him.",
  [(RTI,[16,17])]),
q("rti_second_appeal","multi-page","What is the time limit for a second appeal under the RTI Act and where is it filed?",
  "A second appeal lies with the Central Information Commission or State Information Commission within ninety days from the date on which the first appeal decision should have been made or was actually received; it may be admitted later if the appellant was prevented by sufficient cause.",
  [(RTI,[15,16])]),
q("dpdp_children","multi-page","What must a Data Fiduciary do before processing a child's personal data, and who counts as a child?",
  "A child is an individual who has not completed eighteen years of age. Before processing a child's personal data, the Data Fiduciary must obtain the verifiable consent of the parent (or lawful guardian) in the prescribed manner.",
  [(DP,[2,8])]),
q("rti_life_liberty","multi-page","How quickly must information be provided under the RTI Act if it concerns the life or liberty of a person, compared with the normal deadline?",
  "Normally within thirty days of receipt of the request; where the information concerns the life or liberty of a person, it must be provided within forty-eight hours of receipt of the request.",
  [(RTI,[7])], notes="two clauses same page; kept in multi-page bucket as a two-fact question"),
# ---- comparison (cross-document) ----
q("cmp_appeal_periods","comparison","Compare the time limits for filing appeals under the DPDP Act and the RTI Act.",
  "Under the DPDP Act, an appeal against a Data Protection Board order goes to the Appellate Tribunal within sixty days. Under the RTI Act, a first appeal goes to a senior officer within thirty days and a second appeal goes to the Central or State Information Commission within ninety days.",
  [(DP,[15]),(RTI,[15,16])]),
q("cmp_penalties","comparison","How do the maximum penalties differ between the RTI Act and the DPDP Act?",
  "The RTI Act penalises a Public Information Officer two hundred and fifty rupees per day, capped at twenty-five thousand rupees. The DPDP Act's penalties are far larger, going up to two hundred and fifty crore rupees for failing to take reasonable security safeguards against a personal data breach.",
  [(RTI,[16,17]),(DP,[21])]),
q("cmp_rti_8j","comparison","How does the DPDP Act change the personal-information exemption in section 8(1)(j) of the RTI Act?",
  "The original RTI section 8(1)(j) exempts personal information whose disclosure has no relationship to public activity or interest or would cause unwarranted invasion of privacy, unless larger public interest justifies it. The DPDP Act substitutes clause (j) with simply 'information which relates to personal information', removing the public-interest qualification.",
  [(DP,[20]),(RTI,[9])]),
# ---- follow-up (with history) ----
q("fu_rti_liberty","follow-up","And what if it concerns someone's life or liberty?",
  "If the information concerns the life or liberty of a person, it must be provided within forty-eight hours of receipt of the request.",
  [(RTI,[7])],
  history=[{"role":"user","content":"Within how many days must a PIO respond to an RTI request?"},
           {"role":"assistant","content":"Within thirty days of receiving the request [1]."}]),
q("fu_cpa_after_district","follow-up","What about appealing that commission's order further?",
  "An order of the State Commission (in its original jurisdiction) can be appealed to the National Commission within thirty days from the date of the order.",
  [(CPA,[24])],
  history=[{"role":"user","content":"What is the pecuniary jurisdiction of the State Commission?"},
           {"role":"assistant","content":"The State Commission hears complaints where the value exceeds one crore rupees but does not exceed ten crore rupees [1]."}]),
# ---- traps (should refuse with the exact REFUSAL sentence) ----
q("trap_chairperson","trap","Who is the Chairperson of the Data Protection Board?",
  R, [], notes="The Act defines the office but names no person."),
q("trap_gdpr","trap","What does GDPR say about the right to be forgotten?", R, []),
q("trap_fifa","trap","Who won the 2022 FIFA World Cup?", R, []),
q("trap_karnataka_fee","trap","What is the RTI application fee in Karnataka?", R, [],
  notes="The Act only says fees 'as may be prescribed'; no amount in the document."),
]
def main():
    for d in D:
        d["should_refuse"] = d["category"] == "trap"
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden_v2.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for d in D:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(D), Counter(d["category"] for d in D), "->", out)


if __name__ == "__main__":
    main()
