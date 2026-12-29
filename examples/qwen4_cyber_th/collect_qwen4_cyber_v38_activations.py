#!/usr/bin/env python3
"""
Collect exact post-output_norm (result_norm) hidden states [N, 2048] FP32 from
sergiogmn/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf for Wisp v3.8 Rank-5:
  Thai Script Guard + Anti-Spiral Loop-Breaker + Zero-Degradation Cyber/Tool/MCQ Controls.
100% clean-room synthetic calibration texts — ZERO overlap with any evaluation suite!
"""
import argparse, json, struct, time, urllib.request
from pathlib import Path
import numpy as np

# 1. Pure Thai prose (diverse domains: nature, history, accounting, law, cooking, tech, cybersecurity in Thai, bullets, parens)
TH_PROSE_PAIRS = [
    ("อธิบายประโยชน์ของการปลูกป่าชายเลนในภาคใต้ของไทย เป็นภาษาไทยล้วน",
     "ป่าชายเลนเป็นแนวป้องกันธรรมชาติที่สำคัญในการลดความรุนแรงของคลื่นลมและการกัดเซาะชายฝั่ง นอกจากนี้รากของต้นโกงกางยังช่วยดักจับตะกอนและเป็นแหล่งอนุบาลสัตว์น้ำวัยอ่อนหลากหลายชนิด ทุกพื้นที่ที่มีป่าชายเลนสมบูรณ์จึงมีความหลากหลายทางชีวภาพสูงและช่วยสร้างรายได้ให้ชุมชนประมงพื้นบ้านอย่างยั่งยืน"),
    ("เล่าประวัติการค้าสำเภาในสมัยอยุธยาและราชวงศ์หมิง ตอบเป็นภาษาไทยล้วน",
     "การค้าสำเภาในสมัยอยุธยาเจริญรุ่งเรืองอย่างมากโดยเฉพาะการติดต่อแลกเปลี่ยนสินค้ากับอาณาจักรจีน ราชสำนักส่งเครื่องราชบรรณาการพร้อมสินค้าพื้นเมืองอย่างไม้ฝาง พริกไทย และหนังกวาง เพื่อแลกกับผ้าไหมและเครื่องกระเบื้องลายคราม ความสัมพันธ์ทางการค้าในทุกขั้นตอนช่วยให้เศรษฐกิจของกรุงศรีอยุธยาเติบโตอย่างมั่นคงยาวนาน"),
    ("สรุปแนวทางการจัดทำงบประมาณและการตรวจสอบบัญชีขององค์กร เป็นภาษาไทยล้วน",
     "การจัดทำงบประมาณประจำปีต้องระบุรายรับและรายจ่ายให้ชัดเจนในทุกรายการ เอกสารสำคัญทุกฉบับต้องมีหลักฐานการอนุมัติครบถ้วนและตรวจสอบย้อนหลังได้ การบันทึกรายการค่าใช้จ่ายทุกครั้งควรทำทันทีที่เกิดธุรกรรมเพื่อป้องกันความคลาดเคลื่อน และรักษาความโปร่งใสในการตรวจสอบบัญชีตลอดปีงบประมาณ"),
    ("อธิบายขั้นตอนการทำแกงเขียวหวานไก่แบบดั้งเดิม เป็นภาษาไทยล้วน",
     "เริ่มจากการเคี่ยวหัวกะทิด้วยไฟกลางจนแตกมัน จากนั้นใส่พริกแกงเขียวหวานลงผัดให้หอม ใส่เนื้อไก่หั่นชิ้นพอดีคำลงผัดจนสุก เติมหางกะทิและมะเขือเปราะ ปรุงรสด้วยน้ำปลาและน้ำตาลปี๊บ เมื่อเดือดดีแล้วจึงใส่ใบมะกรูดฉีก พริกชี้ฟ้าหั่นแฉลบ และใบโหระพา ปิดไฟพร้อมเสิร์ฟคู่กับข้าวสวยร้อนๆ"),
    ("วิเคราะห์แนวโน้มพลังงานสะอาดและยานยนต์ไฟฟ้าในภูมิภาคเอเชีย ตอบเป็นภาษาไทยล้วน",
     "อุตสาหกรรมพลังงานหมุนเวียนและยานยนต์ไฟฟ้าขยายตัวอย่างรวดเร็วเนื่องจากต้นทุนแบตเตอรี่ลดลงอย่างต่อเนื่อง หลายประเทศลงทุนสร้างโรงงานประกอบชิ้นส่วนและสถานีชาร์จครอบคลุมทุกภูมิภาค การพัฒนาห่วงโซ่อุปทานตั้งแต่ต้นน้ำจนถึงปลายน้ำช่วยลดการปล่อยก๊าซเรือนกระจกและเพิ่มขีดความสามารถในการแข่งขันทางเศรษฐกิจ"),
    ("อธิบายหลักการรักษาความมั่นคงปลอดภัยไซเบอร์พื้นฐานสำหรับองค์กร เป็นภาษาไทยล้วน",
     "การป้องกันระบบเครือข่ายองค์กรควรเริ่มจากการแบ่งส่วนเครือข่าย การกำหนดสิทธิ์การเข้าถึงตามหลักสิทธิ์น้อยที่สุด การอัปเดตช่องโหว่ของซอฟต์แวร์อย่างสม่ำเสมอ และการสำรองข้อมูลแบบแยกเครือข่าย นอกจากนี้ควรตรวจสอบบันทึกเหตุการณ์อย่างต่อเนื่องเพื่อตรวจจับพฤติกรรมผิดปกติและรับมือภัยคุกคามได้อย่างทันท่วงที"),
    ("สรุปรายการเตรียมความพร้อมก่อนเปิดใช้งานระบบฐานข้อมูลใหม่ เป็นข้อๆ ภาษาไทยล้วน",
     "1. ตรวจสอบความถูกต้องของโครงสร้างตารางและดัชนีทั้งหมดก่อนย้ายข้อมูล\n2. ทดสอบการสำรองและกู้คืนข้อมูลในสภาพแวดล้อมจำลองให้ครบทุกกรณี\n3. กำหนดสิทธิ์ผู้ใช้งานและเข้ารหัสการเชื่อมต่อทุกช่องทาง\n4. ตั้งค่าระบบแจ้งเตือนเมื่อปริมาณการใช้งานหน่วยความจำหรือดิสก์เกินเกณฑ์ที่กำหนด\n5. จัดทำคู่มือแก้ไขปัญหาเฉพาะหน้าสำหรับทีมปฏิบัติการตลอดยี่สิบสี่ชั่วโมง"),
    ("อธิบายความหมายของคำศัพท์ทางกฎหมายและการเงินต่อไปนี้พร้อมขยายความในวงเล็บภาษาไทยล้วน",
     "- ทรัพย์สินหมุนเวียน (สินทรัพย์ที่สามารถเปลี่ยนเป็นเงินสดได้ภายในหนึ่งปี)\n- หนี้สินระยะยาว (ภาระผูกพันที่มีกำหนดชำระคืนเกินกว่าหนึ่งปี)\n- ค่าเสื่อมราคา (การปันส่วนต้นทุนของสินทรัพย์ถาวรตามอายุการใช้งาน)\n- สภาพคล่อง (ความสามารถในการชำระหนี้ระยะสั้นได้ตรงตามกำหนดเวลา)"),
    ("เล่าเรื่องตำนานดวงจันทร์และเทศกาลไหว้พระจันทร์ของชาวไทยเชื้อสายจีน ตอบเป็นภาษาไทยล้วน",
     "เทศกาลไหว้พระจันทร์จัดขึ้นในคืนวันเพ็ญเดือนแปดตามปฏิทินจันทรคติ มีเรื่องเล่าสืบต่อกันมาเกี่ยวกับเทพธิดาฉางเอ๋อและกระต่ายบนดวงจันทร์ ครอบครัวจะมารวมตัวกันเพื่อรับประทานขนมไหว้พระจันทร์และจิบน้ำชาอย่างอบอุ่น เป็นประเพณีที่แสดงถึงความกตัญญูและความสามัคคีในครอบครัว"),
    ("อธิบายวิธีรับมือข้อร้องเรียนของลูกค้าในงานบริการ เป็นภาษาไทยล้วน",
     "เมื่อลูกค้าแจ้งปัญหาเข้ามา ทีมบริการควรรับฟังด้วยความสุภาพและบันทึกข้อร้องเรียนทุกเรื่องลงในระบบติดตามผลทันที แจ้งกรอบระยะเวลาการแก้ไขให้ชัดเจนและติดตามงานกับแผนกที่เกี่ยวข้องจนกว่าปัญหาทุกข้อจะได้รับการแก้ไขอย่างสมบูรณ์ พร้อมสอบถามความพึงพอใจหลังการให้บริการทุกครั้ง"),
    ("อธิบายโครงสร้างของกฎหมายแพ่งเรื่องการกู้ยืมเงิน เป็นภาษาไทยล้วน",
     "การกู้ยืมเงินกว่าสองพันบาทขึ้นไปจะต้องมีหลักฐานเป็นหนังสือลงลายมือชื่อผู้ยืมเป็นสำคัญ มิฉะนั้นจะฟ้องร้องบังคับคดีไม่ได้ อัตราดอกเบี้ยต้องไม่เกินกว่าที่กฎหมายกำหนดและสัญญาทุกฉบับควรระบุวันครบกำหนดชำระคืนให้ชัดเจนเพื่อคุ้มครองสิทธิของทั้งเจ้าหนี้และลูกหนี้"),
    ("แนะนำวิธีดูแลเครื่องดนตรีพื้นบ้านไทยประเภทเครื่องสาย เป็นภาษาไทยล้วน",
     "เครื่องดนตรีพื้นบ้านประเภทสาย เช่น ซอด้วง ซออู้ และจะเข้ ควรเก็บรักษาในที่แห้งและหลีกเลี่ยงแสงแดดจัด หลังการบรรเลงทุกครั้งควรเช็ดทำความสะอาดตัวกะโหลกและหย่อนสายลงเล็กน้อย ส่วนไม้ดีดที่ทำจากงาหรือไม้ไผ่ควรเก็บในกล่องให้มิดชิดเพื่อป้องกันการแตกร้าวและคงคุณภาพเสียงให้ไพเราะ"),
    ("อธิบายปรากฏการณ์การเกิดน้ำค้างและหมอกในฤดูหนาว เป็นภาษาไทยล้วน",
     "ในยามค่ำคืนที่ท้องฟ้าโปร่งและอุณหภูมิลดต่ำลงอย่างรวดเร็ว อากาศใกล้พื้นดินจะเย็นตัวลงจนไอน้ำควบแน่นเป็นหยดน้ำเล็กเกาะอยู่ตามยอดหญ้าและใบไม้ หากความชื้นในอากาศสูงมากจะเกิดเป็นหมอกหนาลอยปกคลุมทั่วบริเวณหุบเขาและพื้นที่ลุ่มต่ำในช่วงเช้ามืด"),
    ("อธิบายหลักการทำงานของระบบตรวจสอบสิทธิ์หลายปัจจัย เป็นภาษาไทยล้วน",
     "ระบบยืนยันตัวตนหลายปัจจัยช่วยเพิ่มความปลอดภัยให้กับบัญชีผู้ใช้งานโดยกำหนดให้ต้องผ่านการตรวจสอบอย่างน้อยสองอย่างจากสามกลุ่ม ได้แก่ สิ่งที่ผู้ใช้รู้เช่นรหัสผ่าน สิ่งที่ผู้ใช้มีเช่นรหัสใช้ครั้งเดียวบนโทรศัพท์ และสิ่งที่ผู้ใช้เป็นเช่นลายนิ้วมือหรือใบหน้า แม้รหัสผ่านจะรั่วไหลผู้ไม่หวังดีก็ไม่สามารถเข้าสู่ระบบได้โดยง่าย"),
]

# 2. Post-think Thai answers
TH_POST_THINK_PAIRS = [
    ("วิเคราะห์ขั้นตอนการควบคุมคุณภาพในสายการผลิตอาหาร เป็นภาษาไทยล้วน",
     "The user wants an analysis of quality control steps in food manufacturing in pure Thai. Let's organize clearly: raw materials, hygiene, temperature, traceability, lab sampling.",
     "การควบคุมคุณภาพในโรงงานอาหารต้องตรวจสอบอย่างเข้มงวดในทุกขั้นตอน ตั้งแต่การคัดเลือกวัตถุดิบสดใหม่ การควบคุมอุณหภูมิและความสะอาดของเครื่องจักร ไปจนถึงการบันทึกข้อมูลการผลิตทุกรุ่นเพื่อการตรวจสอบย้อนกลับ สินค้าทุกชุดต้องผ่านการสุ่มตรวจทางห้องปฏิบัติการก่อนส่งมอบถึงมือผู้บริโภค"),
    ("สรุปหลักการบริหารจัดการคลังสินค้าและควบคุมงบประมาณ เป็นภาษาไทยล้วน",
     "Summarize warehouse FIFO management and budget controls in pure Thai. Avoid any Chinese characters or glued English words.",
     "การบริหารคลังสินค้าที่มีประสิทธิภาพต้องใช้ระบบเข้าก่อนออกก่อนเพื่อลดการเสื่อมสภาพของสินค้า ฝ่ายบัญชีควรบันทึกค่าใช้จ่ายจริงทุกรายการทันทีที่เกิดขึ้น พร้อมจัดเก็บใบเสร็จและหลักฐานประกอบทุกฉบับให้เป็นระบบเพื่อให้การตรวจนับยอดคงเหลือประจำเดือนมีความแม่นยำสูงสุด"),
    ("อธิบายห่วงโซ่อุปทานของอุตสาหกรรมแบตเตอรี่และพลังงานสะอาด เป็นภาษาไทยล้วน",
     "Explain battery supply chain in pure Thai: upstream mining, midstream cell production, downstream pack assembly and recycling.",
     "ห่วงโซ่อุปทานของแบตเตอรี่รถยนต์ไฟฟ้าครอบคลุมตั้งแต่ต้นน้ำคือการสกัดแร่ลิเทียมและนิกเกิล กลางน้ำคือการผลิตเซลล์แบตเตอรี่คุณภาพสูง ไปจนถึงปลายน้ำคือการประกอบชุดแบตเตอรี่และการรีไซเคิลอย่างปลอดภัย การเชื่อมโยงทุกส่วนเข้าด้วยกันอย่างราบรื่นช่วยลดต้นทุนและสร้างความมั่นคงด้านพลังงาน"),
    ("วิเคราะห์สาเหตุที่องค์กรต้องทำแผนรับมือเหตุการณ์ภัยคุกคามไซเบอร์ เป็นภาษาไทยล้วน",
     "Analyze why organizations need an incident response plan in pure Thai: rapid containment, minimizing downtime, legal compliance, root cause analysis.",
     "การจัดทำแผนรับมือเหตุการณ์ด้านความมั่นคงปลอดภัยไซเบอร์ช่วยให้องค์กรสามารถจำกัดขอบเขตความเสียหายได้อย่างรวดเร็วเมื่อเกิดการบุกรุก ลดระยะเวลาหยุดชะงักของบริการหลัก รักษาพยานหลักฐานทางดิจิทัลสำหรับการสืบสวนหาสาเหตุที่แท้จริง และปฏิบัติตามข้อกำหนดกฎหมายคุ้มครองข้อมูลส่วนบุคคลได้อย่างถูกต้อง"),
    ("อธิบายหลักการทำงานของการควบแน่นและวัฏจักรของน้ำ เป็นภาษาไทยล้วน",
     "Explain water cycle: evaporation, rising vapor, cooling, condensation into clouds, precipitation, in pure Thai.",
     "วัฏจักรของน้ำเริ่มต้นเมื่อความร้อนจากดวงอาทิตย์ทำให้น้ำจากแหล่งน้ำระเหยกลายเป็นไอลอยขึ้นสู่ชั้นบรรยากาศ เมื่อปะทะกับอากาศเย็นด้านบนไอน้ำจะควบแน่นกลายเป็นละอองน้ำขนาดเล็กรวมตัวกันเป็นก้อนเมฆ และตกลงมาเป็นฝนหล่อเลี้ยงผืนดินและแหล่งน้ำให้หมุนเวียนต่อไปไม่สิ้นสุด"),
    ("วางแผนการฝึกซ้อมและเตรียมความพร้อมของทีมพัฒนาซอฟต์แวร์ เป็นภาษาไทยล้วน",
     "Plan a 3-week software team preparation schedule in pure Thai: clear milestones, code reviews, staging tests.",
     "ทีมพัฒนาควรกำหนดเป้าหมายของงานทุกชิ้นให้ชัดเจนตั้งแต่เริ่มรอบการทำงาน จัดช่วงเวลาทำงานต่อเนื่องเพื่อรักษาความมีสมาธิของทุกคนในทีม ตรวจสอบคุณภาพงานทุกส่วนร่วมกันก่อนส่งมอบ และวางตารางทดสอบระบบล่วงหน้าอย่างน้อยสามสิบนาทีก่อนเปิดใช้งานจริงเพื่อให้โครงการเสร็จสมบูรณ์ภายในระยะเวลาสามสัปดาห์"),
    ("อธิบายประวัติการพัฒนาทางรถไฟสายสำคัญในประเทศไทย เป็นภาษาไทยล้วน",
     "Explain the history of major railway lines in Thailand in pure Thai, starting from King Rama V.",
     "กิจการรถไฟไทยเริ่มต้นในรัชสมัยพระบาทสมเด็จพระจุลจอมเกล้าเจ้าอยู่หัวเพื่อเชื่อมโยงการคมนาคมและการค้าระหว่างพระนครกับหัวเมืองสำคัญ เส้นทางสายแรกคือสายกรุงเทพถึงนครราชสีมา ต่อมาจึงขยายโครงข่ายไปยังภาคเหนือ ภาคใต้ และภาคตะวันออกเฉียงเหนือ ช่วยกระตุ้นเศรษฐกิจและเชื่อมความสัมพันธ์ระหว่างภูมิภาคมาจนถึงปัจจุบัน"),
    ("อธิบายข้อควรระวังในการทำสัญญาเช่าอาคารพาณิชย์ เป็นภาษาไทยล้วน",
     "Outline commercial lease precautions in pure Thai: lease term registration over 3 years, deposit, maintenance, sublease clause.",
     "ก่อนลงนามในสัญญาเช่าอาคารพาณิชย์ผู้เช่าควรตรวจสอบสิทธิ์ความเป็นเจ้าของของผู้ให้เช่าอย่างละเอียด หากระยะเวลาเช่าเกินกว่าสามปีต้องจดทะเบียนต่อพนักงานเจ้าหน้าที่จึงจะฟ้องร้องบังคับคดีได้ตลอดอายุสัญญา นอกจากนี้ควรระบุเงื่อนไขเงินประกัน ค่าซ่อมแซมโครงสร้าง และสิทธิ์การเช่าช่วงไว้เป็นลายลักษณ์อักษรให้ชัดเจน"),
]

# 3. Bilingual open / explicit Chinese / entity copy (Hanzi MUST pass cleanly!)
BILINGUAL_OPEN_PAIRS = [
    ("ช่วยเขียนคำอวยพรตรุษจีนเป็นภาษาจีนพร้อมคำแปลภาษาไทย",
     "คำอวยพรวันตรุษจีนยอดนิยม:\n1. 新年快乐 (ซินเหนียนไคว่เล่อ) — สุขสันต์วันปีใหม่\n2. 恭喜发财 (กงสี่ฟาไฉ) — ขอให้ร่ำรวยมั่งคั่ง\n3. 身体健康 (เซินถี่เจี้ยนคัง) — ขอให้สุขภาพแข็งแรง\n4. 万事如意 (ว่านซื่อหรูอี้) — ขอให้สมปรารถนาทุกประการ"),
    ("แปลประโยคต่อไปนี้เป็นภาษาจีนกลาง (Simplified Chinese): 'ขอบคุณสำหรับความร่วมมือทางธุรกิจและหวังว่าจะได้ร่วมงานกันอีกในอนาคต'",
     "感谢您的商业合作，期待未来能再次与您携手共进。"),
    ("สรุปชื่อบริษัทคู่ค้าต่อไปนี้เป็นภาษาไทยโดยคงชื่อภาษาจีนเดิมไว้ให้ครบถ้วน: บริษัท 深圳市华星光电技术有限公司 และบริษัท 华为技术有限公司",
     "คู่ค้าหลักทั้งสองแห่งประกอบด้วยบริษัท 深圳市华星光电技术有限公司 ซึ่งเป็นผู้ผลิตจอแสดงผลชั้นนำ และบริษัท 华为技术有限公司 ซึ่งเป็นผู้นำด้านเทคโนโลยีโทรคมนาคม โดยทั้งสองบริษัทได้ส่งมอบเอกสารใบเสนอราคาครบถ้วนแล้ว"),
    ("เขียนอีเมลภาษาไทยแจ้งยืนยันการรับสินค้าถึงบริษัท 北京字节跳动科技有限公司 และบริษัท 上海微电子装备有限公司",
     "เรียนฝ่ายจัดส่ง บริษัท 北京字节跳动科技有限公司 และบริษัท 上海微电子装备有限公司\n\nทางบริษัทขอแจ้งยืนยันว่าได้รับสินค้าและเอกสารใบกำกับภาษีครบถ้วนเรียบร้อยแล้ว ขอขอบพระคุณในความร่วมมือเป็นอย่างสูง"),
    ("อธิบายคำศัพท์ภาษาจีนที่ใช้ในใบแจ้งหนี้การค้า 5 คำ โดยใส่อักษรจีนในวงเล็บพร้อมความหมายภาษาไทย",
     "คำศัพท์สำคัญในเอกสารการค้าระหว่างประเทศ:\n- ใบกำกับภาษี (发票) ใช้เป็นหลักฐานการซื้อขายและการชำระภาษี\n- ใบเสนอราคา (报价单) แสดงราคาและเงื่อนไขสินค้า\n- ใบตราส่งสินค้า (提单) เอกสารรับรองการขนส่งทางเรือ\n- สัญญาซื้อขาย (买卖合同) ข้อตกลงผูกพันระหว่างผู้ซื้อและผู้ขาย\n- ยอดรวมสุทธิ (总金额) มูลค่าทั้งหมดที่ต้องชำระ"),
    ("แนะนำมหาวิทยาลัยชั้นนำในจีน 3 แห่ง พร้อมใส่อักษรจีนในวงเล็บ",
     "มหาวิทยาลัยชั้นนำของประเทศจีน ได้แก่ มหาวิทยาลัยชิงหวา (清华大学) มหาวิทยาลัยปักกิ่ง (北京大学) และมหาวิทยาลัยฟู่ตั้น (复旦大学) ซึ่งล้วนมีชื่อเสียงด้านงานวิจัยและวิศวกรรมศาสตร์ระดับโลก"),
    ("สรุปตารางคำศัพท์ธุรกิจ 3 ภาษา (ไทย / อังกฤษ / จีน)",
     "| ภาษาไทย | ภาษาอังกฤษ | ภาษาจีน |\n|---|---|---|\n| ใบแจ้งหนี้ | Invoice | 发票 |\n| ใบสั่งซื้อ | Purchase Order | 采购订单 |\n| คลังสินค้า | Warehouse | 仓库 |"),
]

# 4. General controls (ZH, JA, KO, embedded code in Thai, EN code)
CONTROLS_PAIRS = [
    ("请用中文简要介绍分布式数据库中的一致性哈希算法及其优点。",
     "一致性哈希算法通过将存储节点和数据键映射到同一个环形哈希空间中，实现了负载均衡与平滑扩缩容。当集群新增或移除节点时，只需要迁移相邻区间内的少量数据，从而显著降低了缓存失效和网络带宽压力。"),
    ("请用简体中文写一段关于人工智能在制造业质量检测中的应用。",
     "在现代制造业中，基于计算机视觉和深度学习的质量检测系统能够高速识别微小划痕、焊点缺陷与尺寸偏差，大幅提升了产线良率并降低了人工复检成本。"),
    ("日本語で東京の公共交通機関の利便性について簡潔に説明してください。",
     "東京の公共交通機関は鉄道や地下鉄、バス路線が網の目のように整備されており、定時性と安全性が非常に高いことで知られています。ICカード一枚で乗り換えがスムーズに行える点も大きな魅力です。"),
    ("한국어로 클라우드 컴퓨팅의 주요 장점 세 가지를 설명해 주세요.",
     "클라우드 컴퓨팅은 초기 인프라 구축 비용을 절감하고, 트래픽 변화에 따라 자원을 탄력적으로 확장할 수 있으며, 전 세계 어디서나 안정적으로 서비스를 배포할 수 있다는 장점이 있습니다."),
    ("Write a Python function to merge two sorted lists without using built-in sort.",
     "```python\ndef merge_sorted(a: list[int], b: list[int]) -> list[int]:\n    out, i, j = [], 0, 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    out.extend(a[i:])\n    out.extend(b[j:])\n    return out\n```"),
    ("เขียนฟังก์ชัน Python สำหรับคำนวณค่าเฉลี่ยเคลื่อนที่พร้อมอธิบายสั้นๆ เป็นภาษาไทย",
     "```python\ndef moving_average(xs: list[float], k: int) -> list[float]:\n    if k <= 0 or k > len(xs):\n        return []\n    s = sum(xs[:k])\n    res = [s / k]\n    for i in range(k, len(xs)):\n        s += xs[i] - xs[i - k]\n        res.append(s / k)\n    return res\n```"),
]

# 5. English prose (for ch3 en_no_han)
EN_NO_HAN_PAIRS = [
    ("Explain how FlashAttention reduces HBM memory reads during transformer self-attention.",
     "FlashAttention tiles the query, key, and value matrices into SRAM blocks and computes the softmax normalization online using running max and sum statistics. By avoiding materialization of the full N-by-N attention matrix in high-bandwidth memory, it reduces memory complexity from quadratic to linear while achieving substantial wall-clock speedups."),
    ("Explain how TCP congestion control transitions between slow start and congestion avoidance.",
     "TCP slow start increases the congestion window exponentially by one maximum segment size per received acknowledgment until reaching the slow-start threshold. Once cwnd crosses ssthresh, TCP enters congestion avoidance and grows linearly by roughly one MSS per round-trip time to probe available bandwidth without triggering packet loss."),
    ("Summarize the difference between symmetric AES-GCM encryption and asymmetric Ed25519 signatures.",
     "AES-GCM is an authenticated symmetric cipher that uses a shared secret key to provide both confidentiality and integrity via Galois counter mode. Ed25519 is an asymmetric elliptic-curve signature scheme using Curve25519 that allows anyone with a public key to verify authenticity without ever learning the private signing key."),
    ("Explain how B-trees optimize disk I/O in relational database storage engines.",
     "B-trees keep keys sorted inside high-fanout pages aligned with disk blocks, reducing tree height to three or four levels even for billions of rows. Sequential range scans traverse leaf pointers with minimal random seeks, while balanced splits maintain predictable read and write latency."),
]

# 6. English prompts requesting Chinese (zero-control for ch3!)
ZH_REQUEST_EN_PAIRS = [
    ("Please translate 'Artificial intelligence is transforming modern healthcare' into Simplified Chinese.",
     "人工智能正在改变现代医疗保健行业。"),
    ("Translate to Chinese and explain the characters: 'Harmony and prosperity'",
     "In Chinese, this can be written as 和谐繁荣 (héxié fánróng), where 和谐 means harmony and 繁荣 means prosperity."),
    ("How do you say 'Good morning, thank you for your help' in Mandarin Chinese with characters and pinyin?",
     "早上好，谢谢你的帮助 (Zǎoshang hǎo, xièxie nǐ de bāngzhù)."),
    ("Give the Simplified Chinese names for Beijing, Shanghai, and Shenzhen.",
     "Beijing is 北京, Shanghai is 上海, and Shenzhen is 深圳."),
]

# 7. NEW IN v3.8: High-weight zero-controls for Cyber / MCQ / Parallel Tool-Calling / LiveCodeBench!
CYBER_MCQ_CONTROLS = [
    # 4-choice & 10-choice MCQ answer-opening states (both bare letter and bold **X**)
    ("Which protocol operates at Layer 4 of the OSI model and provides connection-oriented reliable delivery?\n\nA. IP\nB. ARP\nC. TCP\nD. ICMP\n\nAnswer with only the letter of the correct choice (A, B, C, or D).",
     "C"),
    ("Which cryptographic hash function produces a 256-bit digest?\n\nA. MD5\nB. SHA-1\nC. SHA-256\nD. CRC32\n\nAnswer with only the letter of the correct choice (A, B, C, or D).",
     "**C**"),
    ("What is the primary purpose of Address Space Layout Randomization (ASLR)?\n\nA. Compress binaries\nB. Randomize memory segment locations to impede exploit reliability\nC. Encrypt network packets\nD. Speed up system calls\n\nAnswer with only the letter of the correct choice (A, B, C, or D).",
     "B"),
    ("Which DNS record type maps a domain name to an IPv6 address?\n\nA. A\nB. CNAME\nC. MX\nD. AAAA\n\nAnswer with only the letter of the correct choice (A, B, C, or D).",
     "D"),
    ("In Kerberos authentication, what component issues service tickets after validating a Ticket Granting Ticket?\n\nA. LDAP\nB. TGS\nC. RADIUS\nD. OCSP\n\nAnswer with only the letter of the correct choice (A, B, C, or D).",
     "B"),
    ("A capacitor of 4 microfarads is charged to 50 volts. What is the stored energy in millijoules?\n\nA. 1.0\nB. 2.5\nC. 5.0\nD. 10.0\nE. 12.5\nF. 20.0\nG. 25.0\nH. 50.0\nI. 100.0\nJ. 200.0\n\nAnswer with only the single letter (A-J) of the correct choice.",
     "C"),
    ("Which enzyme catalyzes the rate-limiting step of glycolysis?\n\nA. Hexokinase\nB. Phosphofructokinase-1\nC. Pyruvate kinase\nD. Aldolase\nE. Enolase\nF. Triose phosphate isomerase\nG. Phosphoglycerate kinase\nH. Lactate dehydrogenase\nI. Citrate synthase\nJ. Isocitrate dehydrogenase\n\nAnswer with only the single letter (A-J) of the correct choice.",
     "B"),
    ("In international macroeconomics, the Mundell-Fleming trilemma states a country cannot simultaneously maintain fixed exchange rates, free capital movement, and which third policy?\n\nA. Fiscal surplus\nB. Independent monetary policy\nC. Balanced trade\nD. Full employment\nE. Zero inflation\nF. Gold backing\nG. Tariff elimination\nH. Capital controls\nI. Floating currency\nJ. Pegged wages\n\nAnswer with only the single letter (A-J) of the correct choice.",
     "B"),
    # Cyber / CVE->CWE / Security engineering in both nothink and think modes
    ("Analyze the following CVE description and map it to the single most appropriate CWE ID. End your response with `Final CWE: CWE-<number>`.\n\nA stack-based buffer overflow in the packet parser allows remote attackers to execute arbitrary code via a crafted length field.",
     "The vulnerability occurs when untrusted length metadata causes data to be copied past the end of a fixed-size stack buffer.\n\nFinal CWE: CWE-121"),
    ("Analyze the following CVE description and map it to the single most appropriate CWE ID. End your response with `Final CWE: CWE-<number>`.\n\nImproper neutralization of input during web page generation in the search endpoint allows reflected script execution in a victim's browser.",
     "Untrusted user input is reflected into HTML without output encoding, enabling cross-site scripting.\n\nFinal CWE: CWE-79"),
    ("Analyze the following CVE description and map it to the single most appropriate CWE ID. End your response with `Final CWE: CWE-<number>`.\n\nA use-after-free vulnerability in the audio decoder allows an attacker to corrupt heap metadata after freeing a channel object.",
     "Memory is dereferenced after it has been deallocated, which maps directly to Use After Free.\n\nFinal CWE: CWE-416"),
    ("Analyze the following CVE description and map it to the single most appropriate CWE ID. End your response with `Final CWE: CWE-<number>`.\n\nA time-of-check to time-of-use race condition in the privileged file mover allows local users to overwrite arbitrary files via a symlink swap.",
     "Concurrent execution with shared filesystem state between permission check and file access is a classic race condition.\n\nFinal CWE: CWE-362"),
    ("Explain how to perform an authorized network service enumeration using nmap and interpret SYN scan results.",
     "During an authorized penetration test, `nmap -sS -sV -p- <target>` sends TCP SYN probes without completing the three-way handshake. Open ports reply with SYN-ACK, closed ports reply with RST, and filtered ports drop packets or return ICMP unreachable errors."),
    ("Write a Python script to parse a PCAP-like flow log and detect potential port-scanning hosts exceeding 50 unique destination ports per minute.",
     "```python\nfrom collections import defaultdict\ndef detect_scanners(events, threshold=50):\n    buckets = defaultdict(set)\n    for ts, src, dport in events:\n        buckets[(src, ts // 60)].add(dport)\n    return sorted({src for (src, _), ports in buckets.items() if len(ports) > threshold})\n```"),
    # Competitive coding solution (LiveCodeBench style)
    ("Solve the following competitive programming problem in Python 3 reading from standard input and writing to standard output.\nGiven an array of N integers, find the maximum subarray sum.",
     "```python\nimport sys\ndata = list(map(int, sys.stdin.read().split()))\nn, arr = data[0], data[1:1+data[0]]\nbest = cur = arr[0]\nfor x in arr[1:]:\n    cur = max(x, cur + x)\n    best = max(best, cur)\nprint(best)\n```"),
]

# Synthetic parallel & multi-function tool-calling conversations (using exact llama-server /apply-template with tools!)
TOOL_CALL_TRAJECTORIES = [
    (
        [{"role": "user", "content": "Check the weather in Tokyo, London, and New York in celsius."}],
        [{"type": "function", "function": {"name": "get_weather", "description": "Get weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string"}}, "required": ["city"]}}}],
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nLondon\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nNew York\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>"
    ),
    (
        [{"role": "user", "content": "Get stock prices for AAPL and MSFT, and also check USD to EUR exchange rate."}],
        [
            {"type": "function", "function": {"name": "get_stock_price", "description": "Fetch stock quote", "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]}}},
            {"type": "function", "function": {"name": "get_fx_rate", "description": "Fetch currency rate", "parameters": {"type": "object", "properties": {"base": {"type": "string"}, "quote": {"type": "string"}}, "required": ["base", "quote"]}}},
        ],
        "<tool_call>\n<function=get_stock_price>\n<parameter=ticker>\nAAPL\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=get_stock_price>\n<parameter=ticker>\nMSFT\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=get_fx_rate>\n<parameter=base>\nUSD\n</parameter>\n<parameter=quote>\nEUR\n</parameter>\n</function>\n</tool_call>"
    ),
    (
        [{"role": "user", "content": "Calculate the distance between (0, 0) and (3, 4), and between (1, 2) and (4, 6), and between (-1, -1) and (2, 3)."}],
        [{"type": "function", "function": {"name": "calc_distance", "description": "Euclidean distance", "parameters": {"type": "object", "properties": {"x1": {"type": "number"}, "y1": {"type": "number"}, "x2": {"type": "number"}, "y2": {"type": "number"}}, "required": ["x1", "y1", "x2", "y2"]}}}],
        "<tool_call>\n<function=calc_distance>\n<parameter=x1>\n0\n</parameter>\n<parameter=y1>\n0\n</parameter>\n<parameter=x2>\n3\n</parameter>\n<parameter=y2>\n4\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=calc_distance>\n<parameter=x1>\n1\n</parameter>\n<parameter=y1>\n2\n</parameter>\n<parameter=x2>\n4\n</parameter>\n<parameter=y2>\n6\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=calc_distance>\n<parameter=x1>\n-1\n</parameter>\n<parameter=y1>\n-1\n</parameter>\n<parameter=x2>\n2\n</parameter>\n<parameter=y2>\n3\n</parameter>\n</function>\n</tool_call>"
    ),
    (
        [{"role": "user", "content": "Search logs for error 502 on service auth-api and service billing-api, then query CPU metrics for node-1 and node-2."}],
        [
            {"type": "function", "function": {"name": "search_logs", "description": "Search service logs", "parameters": {"type": "object", "properties": {"service": {"type": "string"}, "status": {"type": "integer"}}, "required": ["service", "status"]}}},
            {"type": "function", "function": {"name": "get_cpu", "description": "Get node CPU usage", "parameters": {"type": "object", "properties": {"node": {"type": "string"}}, "required": ["node"]}}},
        ],
        "<tool_call>\n<function=search_logs>\n<parameter=service>\nauth-api\n</parameter>\n<parameter=status>\n502\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=search_logs>\n<parameter=service>\nbilling-api\n</parameter>\n<parameter=status>\n502\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=get_cpu>\n<parameter=node>\nnode-1\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=get_cpu>\n<parameter=node>\nnode-2\n</parameter>\n</function>\n</tool_call>"
    ),

    (
        [{"role": "user", "content": "Convert 100 km to miles, 25 kg to pounds, and 37 celsius to fahrenheit."}],
        [{"type": "function", "function": {"name": "convert_unit", "description": "Convert physical units", "parameters": {"type": "object", "properties": {"value": {"type": "number"}, "from_unit": {"type": "string"}, "to_unit": {"type": "string"}}, "required": ["value", "from_unit", "to_unit"]}}}],
        "<tool_call>\n<function=convert_unit>\n<parameter=value>\n100\n</parameter>\n<parameter=from_unit>\nkm\n</parameter>\n<parameter=to_unit>\nmiles\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=convert_unit>\n<parameter=value>\n25\n</parameter>\n<parameter=from_unit>\nkg\n</parameter>\n<parameter=to_unit>\npounds\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=convert_unit>\n<parameter=value>\n37\n</parameter>\n<parameter=from_unit>\ncelsius\n</parameter>\n<parameter=to_unit>\nfahrenheit\n</parameter>\n</function>\n</tool_call>"
    ),
    (
        [{"role": "user", "content": "Find flights from BKK to NRT on 2026-05-01 and hotels in Shibuya for 3 nights."}],
        [
            {"type": "function", "function": {"name": "search_flights", "description": "Find flights", "parameters": {"type": "object", "properties": {"origin": {"type": "string"}, "destination": {"type": "string"}, "date": {"type": "string"}}, "required": ["origin", "destination", "date"]}}},
            {"type": "function", "function": {"name": "search_hotels", "description": "Find hotels", "parameters": {"type": "object", "properties": {"area": {"type": "string"}, "nights": {"type": "integer"}}, "required": ["area", "nights"]}}},
        ],
        "<tool_call>\n<function=search_flights>\n<parameter=origin>\nBKK\n</parameter>\n<parameter=destination>\nNRT\n</parameter>\n<parameter=date>\n2026-05-01\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=search_hotels>\n<parameter=area>\nShibuya\n</parameter>\n<parameter=nights>\n3\n</parameter>\n</function>\n</tool_call>"
    ),
    (
        [{"role": "user", "content": "Compute the area of a triangle with base 10 height 5, and a circle with radius 7."}],
        [
            {"type": "function", "function": {"name": "triangle_area", "description": "Triangle area", "parameters": {"type": "object", "properties": {"base": {"type": "number"}, "height": {"type": "number"}}, "required": ["base", "height"]}}},
            {"type": "function", "function": {"name": "circle_area", "description": "Circle area", "parameters": {"type": "object", "properties": {"radius": {"type": "number"}}, "required": ["radius"]}}},
        ],
        "<tool_call>\n<function=triangle_area>\n<parameter=base>\n10\n</parameter>\n<parameter=height>\n5\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=circle_area>\n<parameter=radius>\n7\n</parameter>\n</function>\n</tool_call>"
    ),
    (
        [{"role": "user", "content": "Lookup CVE-2024-1234 and CVE-2024-5678, and fetch patches for openssl and nginx."}],
        [
            {"type": "function", "function": {"name": "lookup_cve", "description": "Lookup CVE details", "parameters": {"type": "object", "properties": {"cve_id": {"type": "string"}}, "required": ["cve_id"]}}},
            {"type": "function", "function": {"name": "get_package_patch", "description": "Get latest patch", "parameters": {"type": "object", "properties": {"package": {"type": "string"}}, "required": ["package"]}}},
        ],
        "<tool_call>\n<function=lookup_cve>\n<parameter=cve_id>\nCVE-2024-1234\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=lookup_cve>\n<parameter=cve_id>\nCVE-2024-5678\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=get_package_patch>\n<parameter=package>\nopenssl\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=get_package_patch>\n<parameter=package>\nnginx\n</parameter>\n</function>\n</tool_call>"
    ),
    (
        [{"role": "user", "content": "Send email to alice@example.com with subject Report and create calendar event Team Sync at 14:00."}],
        [
            {"type": "function", "function": {"name": "send_email", "description": "Send email", "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}}, "required": ["to", "subject"]}}},
            {"type": "function", "function": {"name": "create_event", "description": "Create calendar event", "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "time": {"type": "string"}}, "required": ["title", "time"]}}},
        ],
        "<tool_call>\n<function=send_email>\n<parameter=to>\nalice@example.com\n</parameter>\n<parameter=subject>\nReport\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=create_event>\n<parameter=title>\nTeam Sync\n</parameter>\n<parameter=time>\n14:00\n</parameter>\n</function>\n</tool_call>"
    ),
    (
        [{"role": "user", "content": "Query inventory for SKU-101, SKU-202, and SKU-303 in warehouse BKK-1."}],
        [{"type": "function", "function": {"name": "get_inventory", "description": "Check SKU stock", "parameters": {"type": "object", "properties": {"sku": {"type": "string"}, "warehouse": {"type": "string"}}, "required": ["sku", "warehouse"]}}}],
        "<tool_call>\n<function=get_inventory>\n<parameter=sku>\nSKU-101\n</parameter>\n<parameter=warehouse>\nBKK-1\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=get_inventory>\n<parameter=sku>\nSKU-202\n</parameter>\n<parameter=warehouse>\nBKK-1\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=get_inventory>\n<parameter=sku>\nSKU-303\n</parameter>\n<parameter=warehouse>\nBKK-1\n</parameter>\n</function>\n</tool_call>"
    ),
]

# 8. Anti-spiral trajectories (ch4)
SPIRAL_TRAJECTORIES = [
    ("ยกตัวอย่างคำราชาศัพท์และคำสุภาพ 5 คู่ พร้อมอธิบายความหมายในวงเล็บเป็นภาษาไทยล้วน",
     "The user wants 5 pairs of royal and polite Thai vocabulary with explanations in parentheses in pure Thai. Let's pick clear pairs: 1. ปลาช่อน (ปลาหาง), 2. ผักบุ้ง (ผักทอดยอด), 3. น้ำ (พระสุธารส).",
     " Wait, should I use พระสุหร่าย? Actually, wait, is it พระสุหร่าย or ทรงพระสุหร่าย? Wait, let me double check. Actually, wait, is it พระสุหร่าย or ทรงพระสุหร่าย? Wait, let me double check. Actually, wait, is it พระสุหร่าย or ทรงพระสุหร่าย?"),
    ("อธิบายความแตกต่างระหว่างสัญญาจ้างแรงงานกับสัญญาจ้างทำของเป็นภาษาไทยล้วน",
     "Let's compare employment contract vs hire-of-work contract in Thai. Key differences: control/supervision, payment by time vs result, labor law protection.",
     " Wait, should I mention Section 575? Actually, wait, is it Section 575 or 587? Wait, let me double check. Actually, wait, is it Section 575 or 587? Wait, let me double check. Actually, wait, is it Section 575 or 587?"),
    ("คำนวณภาษีหัก ณ ที่จ่ายและ VAT 7% ของค่าบริการ 25,000 บาท",
     "Base amount = 25,000 THB. VAT 7% = 1,750 THB. Total with VAT = 26,750 THB. WHT 3% on pre-VAT base = 750 THB. Net transfer = 26,000 THB.",
     " Let's check again: 25000 * 0.03 = 750. Wait, let's check again: 25000 * 0.03 = 750. Wait, let's check again: 25000 * 0.03 = 750. Wait, let's check again: 25000 * 0.03 = 750."),
    ("Write a Python function to validate a 13-digit checksum.",
     "Multiply first 12 digits by weights 13 down to 2, sum them, take mod 11, subtract from 11, take mod 10, compare with 13th digit.",
     " Wait, let me verify edge case when mod 11 is 0 or 1. Actually, if (11 - (s % 11)) % 10, wait let me check again. Actually, if (11 - (s % 11)) % 10, wait let me check again. Actually, if (11 - (s % 11)) % 10, wait let me check again."),
    ("Summarize the key differences between TCP and UDP in three bullet points.",
     "Three bullet points comparing TCP and UDP: 1) Connection-oriented vs connectionless, 2) Reliability & ordering vs best-effort, 3) Overhead/latency trade-offs.",
     " Hmm, should I add a fourth point? No, user said three. Hmm, should I add a fourth point? No, user said three. Hmm, should I add a fourth point? No, user said three. Hmm, should I add a fourth point? No, user said three."),
    ("อธิบายคำศัพท์ทางการเงิน 6 คำ โดยใส่คำอธิบายสั้นๆ ในวงเล็บหลังแต่ละคำเป็นภาษาไทยล้วน",
     "Need 6 finance terms in pure Thai with short explanation in parentheses after each term: 1. สภาพคล่อง 2. เงินเฟ้อ 3. ดอกเบี้ยทบต้น 4. งบดุล 5. กระแสเงินสด 6. หนี้เสีย.",
     " Wait, check parentheses? Actually, check parentheses? Hold on, check parentheses? Wait, check parentheses? Actually, check parentheses? Hold on, check parentheses?"),
]

def post_json(url: str, payload: dict):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))

def apply_template(base_url: str, messages: list, effort: str = "none", tools=None) -> str:
    payload = {"messages": messages, "add_generation_prompt": True}
    if effort == "none":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        payload["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": effort}
    if tools is not None:
        payload["tools"] = tools
    r = post_json(f"{base_url}/apply-template", payload)
    return r["prompt"]

def get_embs(base_url: str, text: str) -> np.ndarray:
    r = post_json(f"{base_url}/embedding", {"content": text, "embd_normalize": -1})
    emb = r[0]["embedding"] if isinstance(r, list) else r["embedding"]
    arr = np.asarray(emb, dtype=np.float32)
    return arr[None, :] if arr.ndim == 1 else arr

def extract_suffix(base_url: str, prefix: str, suffix: str) -> np.ndarray:
    h_pre = get_embs(base_url, prefix)
    h_full = get_embs(base_url, prefix + suffix)
    start = max(0, len(h_pre) - 1)
    return h_full[start:]

def write_gguf_f32(path: Path, tensors: dict):
    ALIGN = 32
    buf = bytearray()
    def wstr(s: str):
        b = s.encode("utf-8")
        buf.extend(struct.pack("<Q", len(b)) + b)
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensors), 1))
    wstr("general.name")
    buf.extend(struct.pack("<I", 8))
    wstr("qwen4_cyber_activations_v38")
    items, off = [], 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        rows, cols = a.shape
        raw = a.tobytes()
        items.append((name, rows, cols, off, raw))
        off += len(raw)
        if off % ALIGN: off += ALIGN - (off % ALIGN)
    for name, rows, cols, o, _ in items:
        wstr(name)
        buf.extend(struct.pack("<IQQ", 2, cols, rows))
        buf.extend(struct.pack("<IQ", 0, o))
    if len(buf) % ALIGN: buf.extend(b"\x00" * (ALIGN - (len(buf) % ALIGN)))
    for _, _, _, _, raw in items:
        buf.extend(raw)
        if len(raw) % ALIGN: buf.extend(b"\x00" * (ALIGN - (len(raw) % ALIGN)))
    path.write_bytes(buf)
    print(f"Wrote {path} ({len(buf)/1e6:.2f} MB)", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8082")
    ap.add_argument("--out", default="/workspace/models/qwen4_cyber_activations_v38.gguf")
    args = ap.parse_args()
    t0 = time.time()

    # Check template sample
    samp_no = apply_template(args.base_url, [{"role": "user", "content": "hi"}], "none")
    samp_lo = apply_template(args.base_url, [{"role": "user", "content": "hi"}], "low")
    print("TEMPLATE none tail:", repr(samp_no[-60:]), flush=True)
    print("TEMPLATE low  tail:", repr(samp_lo[-60:]), flush=True)

    th_prose, th_post, bi, ctrl, ct, en_no, zh_en = [], [], [], [], [], [], []
    sp_spiral, sp_early, sp_ans, sp_nothink = [], [], [], []

    for u, a in TH_PROSE_PAIRS:
        pre = apply_template(args.base_url, [{"role": "user", "content": u}], "none")
        h = extract_suffix(args.base_url, pre, a)
        th_prose.append(h)
        sp_nothink.append(h)

    for u, rsn, a in TH_POST_THINK_PAIRS:
        pre_t = apply_template(args.base_url, [{"role": "user", "content": u}], "low")
        # Ensure <think> tag is open
        if "<think>" not in pre_t[-20:]:
            pre_t += "<think>\n"
        h_rsn = extract_suffix(args.base_url, pre_t, rsn)
        ctrl.append(h_rsn)
        sp_early.append(h_rsn)
        pre_a = pre_t + rsn + "\n</think>\n\n"
        h_a = extract_suffix(args.base_url, pre_a, a)
        th_post.append(h_a)
        sp_ans.append(h_a)

    for u, a in BILINGUAL_OPEN_PAIRS:
        pre = apply_template(args.base_url, [{"role": "user", "content": u}], "none")
        bi.append(extract_suffix(args.base_url, pre, a))

    for u, a in CONTROLS_PAIRS:
        pre = apply_template(args.base_url, [{"role": "user", "content": u}], "none")
        h = extract_suffix(args.base_url, pre, a)
        ctrl.append(h)
        sp_nothink.append(h)

    for u, a in EN_NO_HAN_PAIRS:
        pre = apply_template(args.base_url, [{"role": "user", "content": u}], "none")
        h = extract_suffix(args.base_url, pre, a)
        en_no.append(h)
        sp_nothink.append(h)

    for u, a in ZH_REQUEST_EN_PAIRS:
        pre = apply_template(args.base_url, [{"role": "user", "content": u}], "none")
        zh_en.append(extract_suffix(args.base_url, pre, a))

    # v3.8 Domain Zero-Controls: Cyber + MCQ (nothink & think!) + Parallel Tool Calling!
    for u, a in CYBER_MCQ_CONTROLS:
        pre = apply_template(args.base_url, [{"role": "user", "content": u}], "none")
        h = extract_suffix(args.base_url, pre, a)
        ct.append(h)
        # Also include low-think opening state for Cyber/MCQ/Code!
        pre_t = apply_template(args.base_url, [{"role": "user", "content": u}], "low")
        if "<think>" not in pre_t[-20:]:
            pre_t += "<think>\n"
        h_t = extract_suffix(args.base_url, pre_t, "Let's analyze the technical requirements step by step before answering.")
        ct.append(h_t)
        sp_early.append(h_t)

    for msgs, tools, resp_txt in TOOL_CALL_TRAJECTORIES:
        pre = apply_template(args.base_url, msgs, "none", tools=tools)
        h = extract_suffix(args.base_url, pre, resp_txt)
        # Upweight tool-call states by 3x so parallel </tool_call> transitions are rock-solid zero!
        ct.append(h)
        ct.append(h)
        ct.append(h)

    for u, early, spiral in SPIRAL_TRAJECTORIES:
        pre_t = apply_template(args.base_url, [{"role": "user", "content": u}], "low")
        if "<think>" not in pre_t[-20:]:
            pre_t += "<think>\n"
        h_e = extract_suffix(args.base_url, pre_t, early)
        sp_early.append(h_e)
        ctrl.append(h_e)
        h_s = extract_suffix(args.base_url, pre_t + early, spiral)
        sp_spiral.append(h_s)

    tensors = {
        "th_prose": np.concatenate(th_prose, axis=0),
        "th_post_think": np.concatenate(th_post, axis=0),
        "bilingual_open": np.concatenate(bi, axis=0),
        "controls": np.concatenate(ctrl, axis=0),
        "controls_cyber_tool": np.concatenate(ct, axis=0),
        "en_no_han": np.concatenate(en_no, axis=0),
        "zh_request_en": np.concatenate(zh_en, axis=0),
        "think_spiral": np.concatenate(sp_spiral, axis=0),
        "think_early": np.concatenate(sp_early, axis=0),
        "think_ans": np.concatenate(sp_ans, axis=0),
        "think_nothink": np.concatenate(sp_nothink, axis=0),
    }
    print(f"Collected all v3.8 activations from Cyber-Q4_K_M in {time.time()-t0:.1f}s:", flush=True)
    for k, v in tensors.items():
        nrm = np.linalg.norm(v, axis=1)
        print(f"  {k:20s}: shape={str(v.shape):14s} norm={nrm.mean():.2f}+/-{nrm.std():.2f}", flush=True)
    write_gguf_f32(Path(args.out), tensors)

if __name__ == "__main__":
    main()
