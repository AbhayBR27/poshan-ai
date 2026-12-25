use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use flate2::read::GzDecoder;
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct IsotonicCurve {
    pub x_thresholds: Vec<f64>,
    pub y_thresholds: Vec<f64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BandMetadata {
    pub slug: String,
    pub model_files: HashMap<String, String>,
    pub cqr_margin: f64,
    pub classes: Vec<String>,
    pub class_multipliers: HashMap<String, f64>,
    pub isotonic_calibrators: HashMap<String, IsotonicCurve>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TrackMetadata {
    pub features: Vec<String>,
    pub categorical_features: Vec<String>,
    pub numeric_features: Vec<String>,
    pub cqr_margin_global: f64,
    pub cqr_margins_by_band: HashMap<String, f64>,
    pub bands: HashMap<String, BandMetadata>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AuxiliaryMetadata {
    pub target: String,
    pub model_file: String,
    pub features: Vec<String>,
    pub applicable_age_months_max: Option<f64>,
    pub isotonic_calibrator: IsotonicCurve,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BundleMetadata {
    pub schema_version: String,
    pub who_classes: Vec<String>,
    pub who_to_risk_tier: HashMap<String, String>,
    pub low_confidence_threshold: f64,
    pub known_region_urbanicity: HashMap<String, String>,
    pub guidance_templates: HashMap<String, String>,
    pub disclaimer: String,
    pub categorical_features: Vec<String>,
    pub categorical_maps: HashMap<String, HashMap<String, usize>>,
    pub tracks: HashMap<String, TrackMetadata>,
    pub auxiliary: HashMap<String, AuxiliaryMetadata>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawTreeNode {
    Leaf {
        leaf_value: f64,
    },
    Split {
        split_feature: usize,
        threshold: serde_json::Value,
        decision_type: String,
        default_left: bool,
        left_child: Box<RawTreeNode>,
        right_child: Box<RawTreeNode>,
    },
}

#[derive(Debug, Deserialize)]
struct RawTreeInfo {
    tree_index: usize,
    tree_structure: RawTreeNode,
}

#[derive(Debug, Deserialize)]
struct RawBoosterDump {
    num_class: usize,
    num_tree_per_iteration: usize,
    objective: Option<String>,
    tree_info: Vec<RawTreeInfo>,
}

#[derive(Debug, Clone)]
enum TreeNode {
    Leaf(f64),
    NumericSplit {
        feature: usize,
        threshold: f64,
        default_left: bool,
        left: Box<TreeNode>,
        right: Box<TreeNode>,
    },
    CategoricalSplit {
        feature: usize,
        categories: Vec<u32>,
        default_left: bool,
        left: Box<TreeNode>,
        right: Box<TreeNode>,
    },
}

#[derive(Debug, Clone)]
struct Tree {
    index: usize,
    root: TreeNode,
}

#[derive(Debug, Clone)]
pub struct LightGbmModel {
    pub num_tree_per_iteration: usize,
    pub is_binary: bool,
    trees: Vec<Tree>,
}

impl LightGbmModel {
    pub fn load_gz(path: &Path, expected_num_features: usize) -> Result<Self, String> {
        let compressed = std::fs::read(path)
            .map_err(|e| format!("Failed to open model {}: {e}", path.display()))?;
        let mut decoder = GzDecoder::new(&compressed[..]);
        let mut json_bytes = Vec::with_capacity(compressed.len() * 8);
        decoder
            .read_to_end(&mut json_bytes)
            .map_err(|e| format!("Failed to decompress model {}: {e}", path.display()))?;
        let raw: RawBoosterDump = serde_json::from_slice(&json_bytes)
            .map_err(|e| format!("Failed to parse model {}: {e}", path.display()))?;

        let is_binary = raw
            .objective
            .as_deref()
            .map(|o| o.starts_with("binary"))
            .unwrap_or(false);

        let mut trees = Vec::with_capacity(raw.tree_info.len());
        for t in raw.tree_info {
            trees.push(Tree {
                index: t.tree_index,
                root: compile_node(t.tree_structure, expected_num_features)?,
            });
        }

        let _ = raw.num_class;
        Ok(Self {
            num_tree_per_iteration: raw.num_tree_per_iteration.max(1),
            is_binary,
            trees,
        })
    }

    pub fn predict(&self, features: &[f64]) -> Vec<f64> {
        let k = self.num_tree_per_iteration;
        let mut scores = vec![0.0_f64; k];
        for tree in &self.trees {
            if let Some(slot) = scores.get_mut(tree.index % k) {
                *slot += eval_tree(&tree.root, features);
            }
        }
        if k == 1 {
            if self.is_binary {
                let s = scores.first().copied().unwrap_or(0.0);
                vec![1.0 / (1.0 + (-s).exp())]
            } else {
                scores
            }
        } else {
            let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut exps: Vec<f64> = scores.into_iter().map(|s| (s - max_s).exp()).collect();
            let sum: f64 = exps.iter().sum();
            if sum > 0.0 {
                for e in &mut exps {
                    *e /= sum;
                }
            }
            exps
        }
    }
}

fn compile_node(raw: RawTreeNode, expected_num_features: usize) -> Result<TreeNode, String> {
    match raw {
        RawTreeNode::Leaf { leaf_value } => Ok(TreeNode::Leaf(leaf_value)),
        RawTreeNode::Split {
            split_feature,
            threshold,
            decision_type,
            default_left,
            left_child,
            right_child,
        } => {
            if split_feature >= expected_num_features {
                return Err(format!(
                    "Tree split_feature {split_feature} >= expected_num_features {expected_num_features}"
                ));
            }
            let left = Box::new(compile_node(*left_child, expected_num_features)?);
            let right = Box::new(compile_node(*right_child, expected_num_features)?);
            if decision_type == "<=" {
                let thr = threshold
                    .as_f64()
                    .ok_or_else(|| format!("Expected numeric threshold, got {threshold}"))?;
                Ok(TreeNode::NumericSplit {
                    feature: split_feature,
                    threshold: thr,
                    default_left,
                    left,
                    right,
                })
            } else if decision_type == "==" {
                let thr_str = threshold
                    .as_str()
                    .ok_or_else(|| format!("Expected string categorical threshold, got {threshold}"))?;
                let categories = thr_str
                    .split("||")
                    .filter(|s| !s.is_empty())
                    .map(|s| {
                        s.parse::<u32>()
                            .map_err(|e| format!("Invalid category id '{s}': {e}"))
                    })
                    .collect::<Result<Vec<u32>, _>>()?;
                Ok(TreeNode::CategoricalSplit {
                    feature: split_feature,
                    categories,
                    default_left,
                    left,
                    right,
                })
            } else {
                Err(format!("Unsupported LightGBM decision_type '{decision_type}'"))
            }
        }
    }
}

#[inline]
fn eval_tree(mut node: &TreeNode, features: &[f64]) -> f64 {
    loop {
        match node {
            TreeNode::Leaf(val) => return *val,
            TreeNode::NumericSplit {
                feature,
                threshold,
                default_left,
                left,
                right,
            } => {
                let val = features.get(*feature).copied().unwrap_or(f64::NAN);
                let go_left = if val.is_nan() {
                    *default_left
                } else {
                    val <= *threshold
                };
                node = if go_left { left } else { right };
            }
            TreeNode::CategoricalSplit {
                feature,
                categories,
                default_left,
                left,
                right,
            } => {
                let val = features.get(*feature).copied().unwrap_or(f64::NAN);
                let go_left = if val.is_nan() {
                    *default_left
                } else {
                    let code = val as u32;
                    categories.contains(&code)
                };
                node = if go_left { left } else { right };
            }
        }
    }
}

#[inline]
pub fn interp_isotonic(x: f64, curve: &IsotonicCurve) -> f64 {
    let xs = &curve.x_thresholds;
    let ys = &curve.y_thresholds;
    if xs.is_empty() || ys.is_empty() || xs.len() != ys.len() {
        return x;
    }
    if !x.is_finite() {
        return ys.first().copied().unwrap_or(0.0);
    }
    let first_x = xs[0];
    let first_y = ys[0];
    if x <= first_x {
        return first_y;
    }
    let last = xs.len() - 1;
    if x >= xs[last] {
        return ys[last];
    }
    let idx = xs.partition_point(|&v| v <= x);
    if idx == 0 {
        return first_y;
    }
    let (Some(&x0), Some(&x1), Some(&y0), Some(&y1)) = (
        xs.get(idx - 1),
        xs.get(idx),
        ys.get(idx - 1),
        ys.get(idx),
    ) else {
        return first_y;
    };
    let denom = x1 - x0;
    if denom.abs() < 1e-15 {
        y0
    } else {
        y0 + ((x - x0) / denom) * (y1 - y0)
    }
}

#[derive(Debug, Clone)]
pub struct BandModels {
    pub bmi_point: LightGbmModel,
    pub bmi_q10: LightGbmModel,
    pub bmi_q90: LightGbmModel,
    pub status_clf: LightGbmModel,
}

#[derive(Debug, Clone)]
pub struct FeatureInput {
    pub age_months: f64,
    pub age_years: f64,
    pub sex: String,
    pub region: String,
    pub urban_rural: Option<String>,
    pub dietary_diversity: Option<String>,
    pub food_security_tier: Option<String>,
    pub activity_level: Option<String>,
    pub diet_quality_rating: Option<String>,
    pub recent_illness: Option<String>,
    pub wealth_quintile: Option<f64>,
    pub household_size: Option<f64>,
    pub improved_water: Option<f64>,
    pub improved_sanitation: Option<f64>,
    pub food_groups_count: Option<f64>,
    pub ever_breastfed: Option<f64>,
    pub meals_out_per_week: Option<f64>,
    pub illness_fever: Option<f64>,
    pub illness_cough: Option<f64>,
    pub illness_diarrhea: Option<f64>,
    pub muac_cm: Option<f64>,
    pub muac_age_ratio: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct TrackPrediction {
    pub age_band: &'static str,
    pub predicted_bmi: f64,
    pub bmi_interval_80pct: [f64; 2],
    pub raw_class_probabilities: HashMap<String, f64>,
    pub class_probabilities: HashMap<String, f64>,
    pub class_multipliers: HashMap<String, f64>,
}

#[derive(Debug, Clone)]
pub struct AuxiliaryPrediction {
    pub stunting_risk: Option<f64>,
    pub wasting_risk: Option<f64>,
    pub anaemia_risk: f64,
}

#[derive(Debug, Clone)]
pub struct RustBundle {
    pub metadata: BundleMetadata,
    band_models: HashMap<String, HashMap<String, BandModels>>,
    aux_models: HashMap<String, LightGbmModel>,
}

impl RustBundle {
    pub fn load(bundle_dir: &Path) -> Result<Self, String> {
        let meta_path = bundle_dir.join("metadata.json");
        let meta_file = File::open(&meta_path)
            .map_err(|e| format!("Failed to open {}: {e}", meta_path.display()))?;
        let metadata: BundleMetadata = serde_json::from_reader(BufReader::new(meta_file))
            .map_err(|e| format!("Failed to parse {}: {e}", meta_path.display()))?;

        let mut band_jobs: Vec<(String, String, String, PathBuf, usize)> = Vec::new();
        for (track_name, track_meta) in &metadata.tracks {
            let n_feats = track_meta.features.len();
            for (band_name, band_meta) in &track_meta.bands {
                for curve in band_meta.isotonic_calibrators.values() {
                    if curve.x_thresholds.is_empty() || curve.x_thresholds.len() != curve.y_thresholds.len() {
                        return Err(format!("Invalid isotonic curve in {track_name}/{band_name}"));
                    }
                }
                for key in ["bmi_point", "bmi_q10", "bmi_q90", "status_clf"] {
                    let rel = band_meta
                        .model_files
                        .get(key)
                        .ok_or_else(|| format!("Missing model_files[{key}] for {track_name}/{band_name}"))?;
                    band_jobs.push((
                        track_name.clone(),
                        band_name.clone(),
                        key.to_string(),
                        bundle_dir.join(rel),
                        n_feats,
                    ));
                }
            }
        }

        let mut aux_jobs: Vec<(String, PathBuf, usize)> = Vec::new();
        for (aux_name, aux_meta) in &metadata.auxiliary {
            if aux_meta.isotonic_calibrator.x_thresholds.is_empty()
                || aux_meta.isotonic_calibrator.x_thresholds.len()
                    != aux_meta.isotonic_calibrator.y_thresholds.len()
            {
                return Err(format!("Invalid isotonic curve in auxiliary/{aux_name}"));
            }
            aux_jobs.push((
                aux_name.clone(),
                bundle_dir.join(&aux_meta.model_file),
                aux_meta.features.len(),
            ));
        }

        let mut loaded_band: HashMap<(String, String, String), LightGbmModel> = HashMap::new();
        let mut aux_models: HashMap<String, LightGbmModel> = HashMap::new();

        std::thread::scope(|scope| -> Result<(), String> {
            let band_handles: Vec<_> = band_jobs
                .into_iter()
                .map(|(t, b, k, p, nf)| {
                    scope.spawn(move || {
                        let m = LightGbmModel::load_gz(&p, nf)?;
                        Ok::<_, String>((t, b, k, m))
                    })
                })
                .collect();
            let aux_handles: Vec<_> = aux_jobs
                .into_iter()
                .map(|(name, p, nf)| {
                    scope.spawn(move || {
                        let m = LightGbmModel::load_gz(&p, nf)?;
                        Ok::<_, String>((name, m))
                    })
                })
                .collect();

            for h in band_handles {
                let (t, b, k, m) = h
                    .join()
                    .map_err(|_| "Model loader thread panicked".to_string())??;
                loaded_band.insert((t, b, k), m);
            }
            for h in aux_handles {
                let (name, m) = h
                    .join()
                    .map_err(|_| "Auxiliary loader thread panicked".to_string())??;
                aux_models.insert(name, m);
            }
            Ok(())
        })?;

        let mut band_models: HashMap<String, HashMap<String, BandModels>> = HashMap::new();
        for (track_name, track_meta) in &metadata.tracks {
            let mut per_band = HashMap::new();
            for band_name in track_meta.bands.keys() {
                let mut take = |key: &str| -> Result<LightGbmModel, String> {
                    loaded_band
                        .remove(&(track_name.clone(), band_name.clone(), key.to_string()))
                        .ok_or_else(|| format!("Missing loaded model {track_name}/{band_name}/{key}"))
                };
                per_band.insert(
                    band_name.clone(),
                    BandModels {
                        bmi_point: take("bmi_point")?,
                        bmi_q10: take("bmi_q10")?,
                        bmi_q90: take("bmi_q90")?,
                        status_clf: take("status_clf")?,
                    },
                );
            }
            band_models.insert(track_name.clone(), per_band);
        }

        Ok(Self {
            metadata,
            band_models,
            aux_models,
        })
    }

    pub fn infer_urban_rural(&self, region: &str) -> Option<String> {
        if let Some(known) = self.metadata.known_region_urbanicity.get(region) {
            return Some(known.clone());
        }
        let low = region.to_ascii_lowercase();
        if low.contains("rural") {
            Some("Rural".to_string())
        } else if low.contains("urban") || low.contains("sector") || low.contains("city") {
            Some("Urban".to_string())
        } else {
            None
        }
    }

    pub fn encode_features(&self, track_name: &str, input: &FeatureInput) -> Result<Vec<f64>, String> {
        let track_meta = self
            .metadata
            .tracks
            .get(track_name)
            .ok_or_else(|| format!("Unknown track '{track_name}'"))?;

        let encode_cat = |col: &str, val: Option<&str>| -> f64 {
            let Some(v) = val else {
                return f64::NAN;
            };
            self.metadata
                .categorical_maps
                .get(col)
                .and_then(|m| m.get(v))
                .map(|&idx| idx as f64)
                .unwrap_or(f64::NAN)
        };

        let urban_rural = input
            .urban_rural
            .clone()
            .or_else(|| self.infer_urban_rural(&input.region));

        let mut vec = Vec::with_capacity(track_meta.features.len());
        for feat in &track_meta.features {
            let val = match feat.as_str() {
                "sex" => encode_cat("sex", Some(input.sex.as_str())),
                "region" => encode_cat("region", Some(input.region.as_str())),
                "urban_rural" => encode_cat("urban_rural", urban_rural.as_deref()),
                "dietary_diversity" => encode_cat("dietary_diversity", input.dietary_diversity.as_deref()),
                "food_security_tier" => encode_cat("food_security_tier", input.food_security_tier.as_deref()),
                "activity_level" => encode_cat("activity_level", input.activity_level.as_deref()),
                "diet_quality_rating" => encode_cat("diet_quality_rating", input.diet_quality_rating.as_deref()),
                "recent_illness" => encode_cat("recent_illness", input.recent_illness.as_deref()),
                "age_months" => input.age_months,
                "age_years" => input.age_years,
                "wealth_quintile" => input.wealth_quintile.unwrap_or(f64::NAN),
                "household_size" => input.household_size.unwrap_or(f64::NAN),
                "improved_water" => input.improved_water.unwrap_or(f64::NAN),
                "improved_sanitation" => input.improved_sanitation.unwrap_or(f64::NAN),
                "food_groups_count" => input.food_groups_count.unwrap_or(f64::NAN),
                "ever_breastfed" => input.ever_breastfed.unwrap_or(f64::NAN),
                "meals_out_per_week" => input.meals_out_per_week.unwrap_or(f64::NAN),
                "illness_fever" => input.illness_fever.unwrap_or(f64::NAN),
                "illness_cough" => input.illness_cough.unwrap_or(f64::NAN),
                "illness_diarrhea" => input.illness_diarrhea.unwrap_or(f64::NAN),
                "muac_cm" => input.muac_cm.unwrap_or(f64::NAN),
                "muac_age_ratio" => input
                    .muac_age_ratio
                    .or_else(|| input.muac_cm.map(|m| m / (input.age_years + 1.0)))
                    .unwrap_or(f64::NAN),
                other => return Err(format!("Unsupported feature '{other}'")),
            };
            vec.push(val);
        }
        Ok(vec)
    }

    pub fn predict_track(&self, track_name: &str, input: &FeatureInput) -> Result<TrackPrediction, String> {
        let band = age_band_for_months(input.age_months);
        let track_meta = self
            .metadata
            .tracks
            .get(track_name)
            .ok_or_else(|| format!("Missing track metadata '{track_name}'"))?;
        let band_meta = track_meta
            .bands
            .get(band)
            .ok_or_else(|| format!("Missing band '{band}' for '{track_name}'"))?;
        let models = self
            .band_models
            .get(track_name)
            .and_then(|b| b.get(band))
            .ok_or_else(|| format!("Missing models for '{track_name}/{band}'"))?;

        let x = self.encode_features(track_name, input)?;
        let pred_bmi = models
            .bmi_point
            .predict(&x)
            .first()
            .copied()
            .ok_or_else(|| "Empty prediction from bmi_point".to_string())?;
        let margin = band_meta.cqr_margin;
        let raw_q10 = models
            .bmi_q10
            .predict(&x)
            .first()
            .copied()
            .ok_or_else(|| "Empty prediction from bmi_q10".to_string())?;
        let raw_q90 = models
            .bmi_q90
            .predict(&x)
            .first()
            .copied()
            .ok_or_else(|| "Empty prediction from bmi_q90".to_string())?;
        let q10 = (raw_q10 - margin).min(pred_bmi);
        let q90 = (raw_q90 + margin).max(pred_bmi);

        let raw_probs = models.status_clf.predict(&x);
        if raw_probs.len() != band_meta.classes.len() {
            return Err("Class count mismatch in status_clf output".to_string());
        }
        let mut raw_map = HashMap::with_capacity(band_meta.classes.len());
        let mut cal_vals = Vec::with_capacity(band_meta.classes.len());
        for (cls_name, &rp) in band_meta.classes.iter().zip(raw_probs.iter()) {
            raw_map.insert(cls_name.clone(), rp);
            let curve = band_meta
                .isotonic_calibrators
                .get(cls_name)
                .ok_or_else(|| format!("Missing isotonic calibrator for '{cls_name}'"))?;
            cal_vals.push(interp_isotonic(rp, curve));
        }

        let sum_cal: f64 = cal_vals.iter().sum();
        let mut cal_map = HashMap::with_capacity(band_meta.classes.len());
        let n_cls = (band_meta.classes.len().max(1)) as f64;
        for (cls_name, cv) in band_meta.classes.iter().zip(cal_vals) {
            let norm = if sum_cal > 0.0 { cv / sum_cal } else { 1.0 / n_cls };
            cal_map.insert(cls_name.clone(), norm);
        }

        Ok(TrackPrediction {
            age_band: band,
            predicted_bmi: pred_bmi,
            bmi_interval_80pct: [q10, q90],
            raw_class_probabilities: raw_map,
            class_probabilities: cal_map,
            class_multipliers: band_meta.class_multipliers.clone(),
        })
    }

    pub fn predict_auxiliary(&self, input: &FeatureInput) -> Result<AuxiliaryPrediction, String> {
        let x_std = self.encode_features("standard", input)?;

        let run_aux = |name: &str| -> Result<f64, String> {
            let meta = self
                .metadata
                .auxiliary
                .get(name)
                .ok_or_else(|| format!("Missing auxiliary metadata '{name}'"))?;
            let model = self
                .aux_models
                .get(name)
                .ok_or_else(|| format!("Missing auxiliary model '{name}'"))?;
            let raw_p = model
                .predict(&x_std)
                .first()
                .copied()
                .ok_or_else(|| format!("Empty prediction from auxiliary/{name}"))?;
            Ok(interp_isotonic(raw_p, &meta.isotonic_calibrator))
        };

        let anaemia_risk = run_aux("anaemia")?;
        let (stunting_risk, wasting_risk) = if input.age_months <= 60.0 {
            (Some(run_aux("stunting")?), Some(run_aux("wasting")?))
        } else {
            (None, None)
        };

        Ok(AuxiliaryPrediction {
            stunting_risk,
            wasting_risk,
            anaemia_risk,
        })
    }
}

pub fn age_band_for_months(age_months: f64) -> &'static str {
    if age_months <= 60.0 {
        "<=60m"
    } else if age_months <= 228.0 {
        "61-228m"
    } else {
        ">228m"
    }
}
