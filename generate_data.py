import numpy as np, pandas as pd
SEED=2026
rng=np.random.default_rng(SEED)
N=1200
# --- Kaspi delivery tariff table (ex VAT, KZT), valid from 1 Jan 2026
# source: https://guide.kaspi.kz/partner/ru/shop/delivery/shipping/q2288
def fee(value, weight, zone):
    z={"City":0,"Kazakhstan":1,"Express":2}[zone]
    if value<1000: return 49
    if value<3000: return 149
    if value<5000: return 199
    if value<10000: return (699,799,799)[z]
    t=[(5,(1099,1299,1699)),(15,(1349,1699,1849)),(30,(2299,3599,3149)),(60,(2899,5649,3599)),(100,(4149,8549,5599)),(1e9,(6449,11999,8449))]
    for lim,v in t:
        if weight<=lim: return v[z]
# --- commission groups (ex VAT) source: konabayev.com/ru/blog/kaspi-commission-2026/
CAT={"Food and medicines":0.064,"Standard goods":0.109,"Jewelry and accessories":0.135}
cat=rng.choice(list(CAT),size=N,p=[0.15,0.72,0.13])
zone=rng.choice(["City","Kazakhstan","Express"],size=N,p=[0.55,0.30,0.15])
# order value: lognormal, median ~7,500 KZT (assumption; chosen so ~half of orders sit in 3k-10k)
val=np.clip(rng.lognormal(np.log(7500),0.95,N),300,250000).round(-1)
# weight by category (assumption)
wmu={"Food and medicines":0.5,"Standard goods":1.2,"Jewelry and accessories":-1.0}
w=np.array([np.exp(rng.normal(wmu[c]+0.25*np.log(v/7500),0.8)) for c,v in zip(cat,val)]).clip(0.05,120).round(2)
# cost of goods share of price: Beta, mean 0.50 (Finance.kz example 37.5%, Konabayev example 56%)
cogs_share=rng.beta(20,20,N)
cogs=(val*cogs_share).round(0)
comm_rate=np.array([CAT[c] for c in cat])
comm=(val*comm_rate*1.16).round(0)          # commission incl. 16% VAT
dfee=np.array([fee(v,x,z) for v,x,z in zip(val,w,zone)])
dvat=(dfee*1.16).round(0)
pack=rng.choice([100,150,200],size=N,p=[.3,.5,.2])
# ads: 40% of orders carry ad cost ~ 1,000 KZT per order (Konabayev example)
ad=np.where(rng.random(N)<0.4,rng.normal(1000,250,N).clip(200,2500),0).round(0)
# returns: 6% of orders; seller pays full delivery, no commission
ret=(rng.random(N)<0.06).astype(int)
profit=np.where(ret==1,-dvat-pack,val-cogs-comm-dvat-pack-ad)
profit=(profit-(0.04*val*(1-ret))).round(0)   # 4% simplified tax on turnover (Finance.kz)
dates=pd.to_datetime("2026-01-01")+pd.to_timedelta(rng.integers(0,181,N),unit="D")
df=pd.DataFrame(dict(order_id=[f"ORD{100000+i}" for i in range(N)],order_date=dates.strftime("%Y-%m-%d"),
  category_group=cat,delivery_zone=zone,order_value_kzt=val,weight_kg=w,cogs_kzt=cogs,commission_incl_vat_kzt=comm,
  delivery_fee_ex_vat_kzt=dfee,delivery_fee_incl_vat_kzt=dvat,packaging_kzt=pack,ad_cost_kzt=ad,returned=ret,profit_kzt=profit))
df["margin_pct"]=(df.profit_kzt/df.order_value_kzt*100).round(2)
df["loss_flag"]=(df.profit_kzt<0).astype(int)

# ---- make the raw file dirty in realistic ways
raw=df.copy()
r=np.random.default_rng(SEED+1)
raw["category_group"]=raw.category_group.where(r.random(N)>0.04,raw.category_group.str.lower())
raw["delivery_zone"]=raw.delivery_zone.where(r.random(N)>0.03,raw.delivery_zone.replace({"City":"city ","Kazakhstan":"KZ","Express":"express"}))
for c,p in [("ad_cost_kzt",0.03),("weight_kg",0.02),("cogs_kzt",0.015)]:
    raw.loc[r.random(N)<p,c]=np.nan
idx=r.choice(N,6,replace=False); raw.loc[idx,"weight_kg"]=-raw.loc[idx,"weight_kg"]          # impossible
idx=r.choice(N,4,replace=False); raw.loc[idx,"order_value_kzt"]=0                              # impossible
idx=r.choice(N,3,replace=False); raw.loc[idx,"order_date"]="2025-12-"+pd.Series(r.integers(10,30,3)).astype(str).values  # before tariff change
raw=pd.concat([raw,raw.sample(15,random_state=3)],ignore_index=True)                           # duplicates
raw=raw.sample(frac=1,random_state=5).reset_index(drop=True)
raw.to_csv("data_raw.csv",index=False)
print(raw.shape)
