// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Included inside vf::measured_v2 after its audited JSON/evidence helpers.
namespace detail::class_v3 {
inline constexpr size_t Width = 47;
inline constexpr const char *Schema = "measured-plan-cost-class-v3";
inline constexpr const char *Layout = "p0_then_candidate_minus_p0_then_domain_onehot_v1";
inline constexpr const char *Scope = "structure-class-marginal-not-domain-conditional";
inline const std::vector<std::pair<const char *, std::vector<const char *>>> &encoding() {
  static const std::vector<std::pair<const char *, std::vector<const char *>>> value = {
    {"dtype", {"f16","bf16","f32","mixed"}}, {"mask", {"full","tail","mixed"}},
    {"reduction", {"none","sum","max","sum_max","other"}},
    {"schedule", {"serial","interleaved","staged"}}};
  return value;
}
inline bool structure(llvm::StringRef key) {
  return key=="elementwise" || key=="mixed_precision" || key=="reduction" ||
         key=="fanout" || key=="memory" || key=="cube_vector";
}
inline bool parseClassPlan(const Object &o,Plan &plan,Check &check) {
  if(!parsePlan(o,plan,check))return false;
  return check(truth(*o.getObject("feature_evidence"),"runtime_value_scope_verified",true),
               "runtime value scope not proved");
}
struct Model {
  std::array<double, Width> means, scales, beta, minimum, maximum;
  double intercept=0, e95=0;
  std::set<std::string> domains;
};
inline bool parseModel(const Object &o, llvm::StringRef className, Model &m, Check &c) {
  const std::pair<const char *,std::array<double,Width> *> fields[] = {
    {"means",&m.means},{"scales",&m.scales},{"coefficients",&m.beta},
    {"minimum",&m.minimum},{"maximum",&m.maximum}};
  for(const auto &field:fields) {
    auto a=o.getArray(field.first);
    if(!c(a && a->size()==Width,"coefficient dimension")) return false;
    for(size_t j=0;j<Width;++j) if(!number(&(*a)[j],(*field.second)[j],c)) return false;
  }
  for(size_t j=0;j<Width;++j)
    if(!c(m.scales[j]>0,"invalid scale") || !c(m.minimum[j]<=m.maximum[j],"invalid domain range"))return false;
  double dev,cal,devFamilies,calFamilies,folds;
  if(!number(o,"intercept",m.intercept,c) || !number(o,"e95",m.e95,c) || !c(m.e95>=0,"negative E95") ||
     !number(o,"development_cases",dev,c) || !number(o,"calibration_cases",cal,c) ||
     !c(dev>=40 && cal>=20,"insufficient profile evidence") ||
     !number(o,"development_families",devFamilies,c) || !number(o,"calibration_families",calFamilies,c) ||
     !c(devFamilies>=2 && calFamilies>=1,"insufficient independent DAG families") ||
     !number(o,"cv_folds",folds,c) || !c(folds==std::min(5.0,devFamilies),"CV fold count mismatch") ||
     !c(o.getString("calibration_scope")==Scope,"calibration scope mismatch"))return false;
  auto domains=o.getArray("admitted_domains");
  if(!c(domains && !domains->empty(),"admitted domains missing or duplicated"))return false;
  std::string previous;
  for(const auto &v:*domains) {
    auto s=v.getAsString();
    if(!c(s && (previous.empty() || *s>previous),"admitted domains missing or duplicated"))return false;
    llvm::SmallVector<llvm::StringRef,5> fields; s->split(fields,'|');
    if(!c(fields.size()==5 && fields[0]==className,"domain/class mismatch"))return false;
    Object d{{"class",fields[0].str()},{"dtype",fields[1].str()},{"mask",fields[2].str()},
             {"reduction",fields[3].str()},{"schedule",fields[4].str()}};
    std::string checked;
    if(!domainKey(d,checked,c) || !c(checked==*s,"invalid admitted domain"))return false;
    previous=s->str();m.domains.insert(previous);
  }
  return true;
}
inline bool profileBody(const Object &o,const Object &expected,Check &c) {
  if(!identity(expected,c) || !c(o.getString("schema")==Schema,"profile schema") ||
     !c(o.getString("feature_layout")==Layout,"feature layout") ||
     !c(o.getString("calibration_scope")==Scope,"calibration scope mismatch"))return false;
  auto id=o.getObject("identity");
  if(!c(id!=nullptr,"profile identity missing") || !identity(*id,c) ||
     !c(equalObject(*id,expected),"profile identity mismatch"))return false;
  auto names=o.getArray("features");
  if(!c(names && names->size()==16,"profile features"))return false;
  for(size_t i=0;i<16;++i)if(!c((*names)[i].getAsString()==Features[i],"profile features"))return false;
  auto enc=o.getArray("domain_encoding");
  if(!c(enc && enc->size()==encoding().size(),"domain encoding mismatch"))return false;
  for(size_t i=0;i<encoding().size();++i) {
    auto part=(*enc)[i].getAsObject();
    auto vals=part?part->getArray("values"):nullptr;
    if(!c(part && part->size()==2 && part->getString("field")==encoding()[i].first &&
          vals && vals->size()==encoding()[i].second.size(),"domain encoding mismatch"))return false;
    for(size_t j=0;j<vals->size();++j)
      if(!c((*vals)[j].getAsString()==encoding()[i].second[j],"domain encoding mismatch"))return false;
  }
  double threshold;
  if(!number(o,"admission_threshold",threshold,c) || !c(threshold==Admission,"admission threshold changed"))return false;
  auto classes=o.getObject("classes");if(!c(classes!=nullptr,"classes missing"))return false;
  for(const auto &kv:*classes) {
    if(!c(structure(kv.first),"unknown structure class"))return false;
    auto cls=kv.second.getAsObject();Model model;
    if(!c(cls!=nullptr,"model malformed") || !parseModel(*cls,kv.first,model,c))return false;
  }
  return true;
}
inline Object selectParsed(const Object &profile,const Object &request) {
  Check c;auto expected=request.getObject("identity");
  if(!c(expected!=nullptr,"request identity missing") || !class_v3::profileBody(profile,*expected,c))return fallback(c.reason);
  auto domain=request.getObject("domain");std::string key;
  if(!c(domain!=nullptr,"domain missing") || !domainKey(*domain,key,c))return fallback(c.reason);
  std::string structureName=domain->getString("class")->str();
  auto cls=profile.getObject("classes")->getObject(structureName);
  if(!c(cls!=nullptr,"unqualified structure class"))return fallback(c.reason);
  Model model;if(!parseModel(*cls,structureName,model,c))return fallback(c.reason);
  if(!c(model.domains.count(key),"unseen complete domain"))return fallback(c.reason);
  auto baseline=request.getObject("p0");Plan p0;
  if(!c(baseline!=nullptr,"P0 missing") || !parseClassPlan(*baseline,p0,c) ||
     !c(p0.id=="P0" && p0.transforms==0,"P0 identity"))return fallback(c.reason);
  auto candidates=request.getArray("candidates");
  if(!c(candidates && candidates->size()<=5,"candidate budget"))return fallback(c.reason);
  std::set<std::string> ids;
  std::vector<const Object *> ordered;
  for(const Value &v:*candidates) {
    auto o=v.getAsObject();std::string id;
    if(!c(o!=nullptr,"candidate malformed") || !str(*o,"id",id,c) ||
       !c(id!="P0" && ids.insert(id).second,"duplicate candidate ID"))return fallback(c.reason);
    if(!c(bool(o->getInteger("transform_count")),"transform count"))return fallback(c.reason);
    ordered.push_back(o);
  }
  std::sort(ordered.begin(),ordered.end(),[](const Object *a,const Object *b){
    auto ta=*a->getInteger("transform_count"),tb=*b->getInteger("transform_count");
    return ta!=tb?ta<tb:*a->getString("id")<*b->getString("id");});
  std::set<std::string> seen{p0.binary};
  Object result=fallback("no qualified candidate");Array rows;
  bool found=false;double best=0;Plan winner;
  for(const auto *o:ordered) {
    Check pc;Plan p;Object row{{"id",o->getString("id")->str()},{"accepted",false}};
    bool valid=parseClassPlan(*o,p,pc);
    if(valid)valid=pc(equalObject(*p.launch,*p0.launch) && p.x[13]==p0.x[13],"candidate launch changed");
    if(valid)valid=pc(seen.insert(p.binary).second,"identical executed binary");
    std::array<double,Width>x{};
    if(valid) {
      for(size_t j=0;j<16;++j){x[j]=p0.x[j];x[j+16]=p.x[j]-p0.x[j];}
      size_t j=32;
      for(const auto &category:encoding())
        for(const auto *value:category.second)x[j++]=domain->getString(category.first)==value?1.0:0.0;
      for(size_t j=0;j<Width;++j)
        if(!pc(x[j]>=model.minimum[j] && x[j]<=model.maximum[j],"outside measured feature range")){valid=false;break;}
    }
    if(valid) {
      double sum=0;
      for(size_t j=0;j<Width;++j)sum+=model.beta[j]*(x[j]-model.means[j])/model.scales[j];
      double gain=model.intercept+sum,lower=gain-model.e95;
      if(std::isfinite(gain) && std::isfinite(lower)) {
        row["predicted_gain"]=gain;row["e95"]=model.e95;row["lower_gain"]=lower;
      }
      valid=pc(std::isfinite(gain) && gain<1,"invalid predicted relative gain") && pc(lower>Admission,"insufficient conservative gain");
      if(valid) {
        row["accepted"]=true;row["reason"]="qualified";
        if(!found || gain>best || (gain==best && (p.transforms<winner.transforms ||
           (p.transforms==winner.transforms && p.id<winner.id)))) {found=true;best=gain;winner=p;}
      }
    }
    if(!valid)row["reason"]=pc.reason;
    rows.push_back(std::move(row));
  }
  result["candidates"]=std::move(rows);result["domain"]=key;
  result["structure_class"]=structureName;result["calibration_scope"]=Scope;
  if(auto h=profile.getString("profile_sha256"))result["profile_sha256"]=h->str();
  if(found){result["selected"]=winner.id;result["reason"]="qualified measured plan";result["executable_code_sha256"]=winner.code;}
  return result;
}
} // namespace detail::class_v3

namespace detail {
inline bool profileBodyAny(const Object &profile,const Object &identity,Check &check) {
  if(profile.getString("schema")==class_v3::Schema)return class_v3::profileBody(profile,identity,check);
  return profileBody(profile,identity,check);
}
inline Object selectAnyParsed(const Object &profile,const Object &request) {
  if(profile.getString("schema")==class_v3::Schema)return class_v3::selectParsed(profile,request);
  return selectParsed(profile,request);
}
} // namespace detail
