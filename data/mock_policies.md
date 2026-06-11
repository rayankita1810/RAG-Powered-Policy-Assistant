# Mock policy snippets

Three small excerpts used as example data and as fixtures for the evals. They cover
exact-fact recall, multi-document synthesis, and a **deliberate conflict** (laptop
spend limit appears as $1,500 in IT-Security and $2,000 in Finance).

In production these are produced by the ingestion pipeline (`src/ingest.py`); here
they're hand-written so the evals have known-good ground truth.

---

## FIN-TRAVEL — Travel & Expense Policy (version 2024-03, effective 2024-03-01, dept: finance)

**§3.2 Meal Allowance**
> Domestic travel meal allowance is reimbursed up to **$75 per day**. Receipts are
> required for any single meal over $25.

**§4.1 International Travel**
> All international travel must receive **written manager pre-approval** before booking.
> Per-diem rates for international destinations are listed in Appendix B.

---

## ITSEC-DEVICE — Device & Endpoint Security Policy (version 2024-01, effective 2024-01-15, dept: it-security)

**§2.4 Hardware Procurement**
> Employee laptop purchases are capped at **$1,500** without VP approval.

**§5.1 Travel with Company Devices**
> When travelling internationally, employees must connect only through the
> **company VPN** and must **register the device** with IT before departure.

---

## FIN-EQUIP — Equipment Reimbursement Policy (version 2024-02, effective 2024-02-01, dept: finance)

**§6.3 Personal Equipment Spend**
> Employees may expense work equipment, including laptops, up to **$2,000** per year.

> ⚠️ **Deliberate conflict:** §6.3 (finance, $2,000) disagrees with ITSEC-DEVICE §2.4
> (it-security, $1,500) on the laptop spend limit. The assistant must surface both,
> not silently pick one (see eval #6).
