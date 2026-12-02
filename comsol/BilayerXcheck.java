/*
 * Independent 2D cross-check of the reduced beam FE model (Section 4.4, Fig. 4 of the paper).
 * Written for COMSOL Multiphysics 6.1 (Structural Mechanics Module) and its Java API.
 *
 * 2D plane-stress bilayer (nu = 0): elastic substrate (E2, h2) under a sorptive
 * coating (h1) with
 *   - Fickian through-thickness diffusion (Transport of Diluted Species, coating only,
 *     surface concentration Cs at the top, no flux elsewhere),
 *   - chemical eigenstrain lam*c,
 *   - standard linear solid in the axial direction, written with one internal strain p:
 *       sigma = EU*(eps - lam*c) - (EU-ER)*p,   taur*dp/dt = (eps_xx - lam*c) - p.
 *     This is imposed as an initial (inelastic) strain lam*c + (EU-ER)/EU*p on an
 *     elastic coating with modulus EU, and p is a coefficient-form PDE with c = 0.
 * No neutral-axis assumption, axial force and moment equilibrium are solved in full.
 * The curvature is the least-squares slope d(eps_xx)/dy in the substrate over the
 * central half of a free bilayer segment (rigid-motion suppression only).
 *
 * Output per case: rows "KAPPA,<tag>,t[s],kappa*h2/eps_c,uptake M/Minf" on stdout
 * (captured by run_xcheck.bat). The tables in data/comsol_out/ hold the same quantities.
 * Cases: m = h1/h2 = 0.5, 2, 5 (Fig. 4 parameters) and m = 2 with a 2x finer mesh.
 */
import com.comsol.model.*;
import com.comsol.model.util.*;
import java.io.*;

public class BilayerXcheck {

  // COMSOL batch may run Java with "limited" security: no System.getProperty,
  // no System.getenv, and Java file I/O only in temporary/application folders.
  // So the output folder is fixed, results are written by COMSOL's own Table export,
  // and errors are collected and rethrown at the end so they land in the COMSOL
  // batch log (%USERPROFILE%\.comsol\v61\logs\batch*.log).
  static final String OUT = "C:\\comsol_xcheck\\out\\";   // model path; edit for your machine
  static final StringBuilder ERR = new StringBuilder();

  static void log(String s) {
    System.out.println(s);
  }

  public static Model run() {
    log("started " + new java.util.Date() + "  OUT=" + OUT);
    double[] ms = {0.5, 2.0, 5.0, 2.0};
    double[] rf = {1.0, 1.0, 1.0, 2.0};
    Model last = null;
    for (int i = 0; i < ms.length; i++) {
      String tag = "m" + String.valueOf(ms[i]).replace('.', 'p') + "_rf" + (int) rf[i];
      log("=== case " + tag + " start " + new java.util.Date());
      try {
        last = runCase(tag, ms[i], rf[i]);
        log("=== case " + tag + " done " + new java.util.Date());
      } catch (Throwable e) {
        StringWriter sw = new StringWriter(); e.printStackTrace(new PrintWriter(sw));
        String msg = "=== case " + tag + " FAILED: " + e + "\n" + sw;
        log(msg);
        ERR.append(msg.length() > 3000 ? msg.substring(0, 3000) : msg).append("\n");
      }
    }
    if (ERR.length() > 0) {
      throw new RuntimeException("XCHECK ERRORS:\n" + ERR);
    }
    // comsolbatch expects run() to hand back a model
    return (last != null) ? last : ModelUtil.create("Xdone");
  }

  public static void main(String[] args) { run(); }

  static Model runCase(String tag, double m, double rf) throws Exception {
    Model model = ModelUtil.create("X" + tag);
    model.modelPath(OUT);

    // ---------------- parameters (Fig. 4 / Section 5 set) ----------------
    model.param().set("h2", "3[um]");
    model.param().set("h1", m + "*h2");
    model.param().set("L", "20*(h1+h2)");
    model.param().set("E2", "170[GPa]");
    model.param().set("ER", "0.85[GPa]");
    model.param().set("EU", "1.7[GPa]");
    model.param().set("taur", "10[s]");
    model.param().set("Dc", "1e-12[m^2/s]");
    model.param().set("lam", "1e-3[m^3/mol]");
    model.param().set("Cs", "1[mol/m^3]");
    model.param().set("epsc", "lam*Cs");
    model.param().set("tau0", "4*h1^2/(pi^2*Dc)");
    model.param().set("tend", "10*max(tau0,taur)");
    model.param().set("tramp", "1e-4*min(tau0,taur)");
    model.param().set("rf", String.valueOf(rf));

    model.component().create("comp1", true);
    model.component("comp1").geom().create("geom1", 2);
    GeomSequence g = model.component("comp1").geom("geom1");
    g.create("r1", "Rectangle");
    g.feature("r1").set("size", new String[]{"L", "h2"});
    g.feature("r1").set("pos", new String[]{"0", "-h2"});
    g.create("r2", "Rectangle");
    g.feature("r2").set("size", new String[]{"L", "h1"});
    g.feature("r2").set("pos", new String[]{"0", "0"});
    g.run();

    // ---------------- selections (coordinate boxes) ----------------
    box(model, "coat", 2, "-L", "2*L", "-h2/10", "h1+h2/10");
    box(model, "sub", 2, "-L", "2*L", "-h2-h2/10", "h2/100");
    box(model, "top", 1, "-L", "2*L", "h1-h2/100", "h1+h2/100");

    // ---------------- diffusion in the coating ----------------
    model.component("comp1").physics().create("tds", "DilutedSpecies", "geom1");
    model.component("comp1").physics("tds").selection().named("coat");
    model.component("comp1").physics("tds").feature("cdm1")
        .set("D_c", new String[]{"Dc", "0", "0", "0", "Dc", "0", "0", "0", "Dc"});
    model.component("comp1").physics("tds").create("conc1", "Concentration", 1);
    model.component("comp1").physics("tds").feature("conc1").selection().named("top");
    model.component("comp1").physics("tds").feature("conc1").setIndex("species", "1", 0);
    model.component("comp1").physics("tds").feature("conc1").setIndex("c0", "Cs*(1-exp(-t/tramp))", 0);

    // ---------------- internal viscous strain p (coating) ----------------
    model.component("comp1").physics().create("pde", "CoefficientFormPDE", "geom1", new String[][]{{"p"}});
    model.component("comp1").physics("pde").selection().named("coat");
    model.component("comp1").physics("pde").feature("cfeq1")
        .set("c", new String[]{"0", "0", "0", "0"});
    model.component("comp1").physics("pde").feature("cfeq1").set("a", "1");
    model.component("comp1").physics("pde").feature("cfeq1").set("da", "taur/(1[s])");
    model.component("comp1").physics("pde").feature("cfeq1").set("f", "solid.eXX-lam*c");

    // ---------------- solid mechanics ----------------
    model.component("comp1").physics().create("solid", "SolidMechanics", "geom1");
    model.component("comp1").physics("solid").prop("Type2D").set("Type2D", "PlaneStress");
    model.component("comp1").physics("solid").prop("StructuralTransientBehavior")
        .set("StructuralTransientBehavior", "Quasistatic");
    model.component("comp1").physics("solid").feature("lemm1").set("E_mat", "userdef");
    model.component("comp1").physics("solid").feature("lemm1").set("E", "E2");
    model.component("comp1").physics("solid").feature("lemm1").set("nu_mat", "userdef");
    model.component("comp1").physics("solid").feature("lemm1").set("nu", "0");
    model.component("comp1").physics("solid").feature("lemm1").set("rho_mat", "userdef");
    model.component("comp1").physics("solid").feature("lemm1").set("rho", "2330");
    model.component("comp1").physics("solid").create("lemm2", "LinearElasticModel", 2);
    model.component("comp1").physics("solid").feature("lemm2").selection().named("coat");
    model.component("comp1").physics("solid").feature("lemm2").set("E_mat", "userdef");
    model.component("comp1").physics("solid").feature("lemm2").set("E", "EU");
    model.component("comp1").physics("solid").feature("lemm2").set("nu_mat", "userdef");
    model.component("comp1").physics("solid").feature("lemm2").set("nu", "0");
    model.component("comp1").physics("solid").feature("lemm2").set("rho_mat", "userdef");
    model.component("comp1").physics("solid").feature("lemm2").set("rho", "1000");
    model.component("comp1").physics("solid").feature("lemm2").create("iss1", "InitialStressandStrain", 2);
    model.component("comp1").physics("solid").feature("lemm2").feature("iss1").set("eil", new String[]{
        "lam*c+(EU-ER)/EU*p", "0", "0",
        "0", "lam*c", "0",
        "0", "0", "lam*c"});
    model.component("comp1").physics("solid").create("rms1", "RigidMotionSuppression", 2);
    model.component("comp1").physics("solid").feature("rms1").selection().all();

    // ---------------- curvature and uptake as global variables ----------------
    model.component("comp1").cpl().create("intsub", "Integration");
    model.component("comp1").cpl("intsub").selection().named("sub");
    model.component("comp1").cpl().create("intcoat", "Integration");
    model.component("comp1").cpl("intcoat").selection().named("coat");
    model.component("comp1").variable().create("var1");
    model.component("comp1").variable("var1").set("wmid", "(x>L/4)*(x<3*L/4)");
    // least-squares slope of eps_xx versus y in the substrate (central half)
    model.component("comp1").variable("var1").set("kap",
        "intsub((y+h2/2)*solid.eXX*wmid)/intsub((y+h2/2)^2*wmid)");
    model.component("comp1").variable("var1").set("kapn", "abs(kap)*h2/epsc");
    model.component("comp1").variable("var1").set("uptake", "intcoat(c)/(L*h1*Cs)");

    // ---------------- mesh ----------------
    // Structured quadrilateral (mapped) mesh. The first run with a free triangular mesh
    // gave 0.73 M DOFs and ran out of memory on the instrument PC; this keeps ~70 k DOFs.
    box(model, "eLcoat", 1, "-L/1000", "L/1000", "-h2/100", "h1+h2/100");
    box(model, "eLsub", 1, "-L/1000", "L/1000", "-h2-h2/100", "h2/100");
    box(model, "eBot", 1, "-L", "2*L", "-h2-h2/100", "-h2+h2/100");
    model.component("comp1").mesh().create("mesh1");
    MeshSequence ms = model.component("comp1").mesh("mesh1");
    ms.create("map1", "Map");
    ms.feature("map1").create("dis1", "Distribution");
    ms.feature("map1").feature("dis1").selection().named("eLcoat");
    ms.feature("map1").feature("dis1").set("numelem", String.valueOf((int) Math.round(16 * rf)));
    ms.feature("map1").create("dis2", "Distribution");
    ms.feature("map1").feature("dis2").selection().named("eLsub");
    ms.feature("map1").feature("dis2").set("numelem", String.valueOf((int) Math.round(8 * rf)));
    ms.feature("map1").create("dis3", "Distribution");
    ms.feature("map1").feature("dis3").selection().named("eBot");
    ms.feature("map1").feature("dis3").set("numelem", String.valueOf((int) Math.round(160 * rf)));
    ms.run();
    log("  mesh built");

    // ---------------- time-dependent study ----------------
    model.study().create("std1");
    model.study("std1").create("time", "Transient");
    model.study("std1").feature("time").set("tlist", "0 10^{range(-3,0.025,log10(tend/1[s]))}");
    try {
      model.study("std1").feature("time").set("rtolactive", true);
      model.study("std1").feature("time").set("rtol", "1e-4");
    } catch (Throwable e) { log("  (rtol not set: " + e + ")"); }

    try {
      model.study("std1").createAutoSequences("all");
    } catch (Throwable e) {
      log("  createAutoSequences failed, using manual solver sequence: " + e);
      model.sol().create("sol1");
      model.sol("sol1").study("std1");
      model.sol("sol1").createAutoSequence("std1");
    }
    tuneSolver(model);
    model.sol("sol1").runAll();

    // ---------------- write t, kappa*h2/eps_c, uptake ----------------
    // A restrictive COMSOL security setting can forbid writing files from a batch class (even
    // model.save and Table export). Results are therefore printed to stdout with a
    // "KAPPA," prefix; run_xcheck.bat redirects the console to out\console_log.txt.
    model.result().numerical().create("gev1", "EvalGlobal");
    double[][] r;
    try {
      model.result().numerical("gev1").set("expr", new String[]{"t", "comp1.kapn", "comp1.uptake"});
      r = model.result().numerical("gev1").getReal();
    } catch (Throwable e) {
      log("  comp1.kapn evaluation failed (" + e + "), trying operator form");
      String w = "(x>L/4)*(x<3*L/4)";
      model.result().numerical("gev1").set("expr", new String[]{"t",
          "abs(comp1.intsub((y+h2/2)*solid.eXX*" + w + ")/comp1.intsub((y+h2/2)^2*" + w + "))*h2/epsc",
          "comp1.intcoat(c)/(L*h1*Cs)"});
      r = model.result().numerical("gev1").getReal();
    }
    int nt = r[0].length;
    StringBuilder sb = new StringBuilder();
    for (int k = 0; k < nt; k++) {
      sb.append("KAPPA,").append(tag).append(',').append(r[0][k]).append(',')
        .append(r[1][k]).append(',').append(r[2][k]).append('\n');
    }
    System.out.print(sb.toString());
    System.out.flush();
    log("  printed " + nt + " rows for " + tag + "  final kapn=" + r[1][nt - 1]);
    ModelUtil.remove(model.tag());
    return null;
  }

  /* Note: the automatic sequence chose a segregated solver and automatic
   * variable scales (c ~ 1e5, p ~ 2e5); Newton failed 20 times at t = 0. The problem is
   * linear and u <-> p are strongly coupled, so use one fully coupled direct solve and
   * physical manual scales. */
  static void tuneSolver(Model model) {
    SolverFeature t1 = model.sol("sol1").feature("t1");
    try {
      String[] tags = t1.feature().tags();
      StringBuilder sb = new StringBuilder("  t1 children:");
      for (String ft : tags) sb.append(' ').append(ft);
      log(sb.toString());
      for (String ft : tags) {
        if (ft.startsWith("se")) { t1.feature().remove(ft); log("  removed segregated " + ft); }
      }
      boolean hasFc = false;
      for (String ft : t1.feature().tags()) if (ft.startsWith("fc")) hasFc = true;
      if (!hasFc) { t1.create("fc1", "FullyCoupled"); log("  created fc1"); }
      for (String ft : t1.feature().tags()) {
        if (ft.startsWith("fc")) {
          t1.feature(ft).set("linsolver", "dDef");
          t1.feature(ft).set("maxiter", "25");
        }
      }
    } catch (Throwable e) { log("  solver retune failed: " + e); }

    String[][] scales = {{"comp1_c", "1"}, {"comp1_p", "1e-3"}, {"comp1_u", "1e-6"}, {"comp1_u2", "1e-6"}};
    for (String[] sc : scales) {
      try {
        model.sol("sol1").feature("v1").feature(sc[0]).set("scalemethod", "manual");
        model.sol("sol1").feature("v1").feature(sc[0]).set("scaleval", sc[1]);
      } catch (Throwable e) { log("  scale " + sc[0] + " not set: " + e); }
    }
    try {
      model.sol("sol1").feature("t1").set("initialstepbdfactive", "on");
      model.sol("sol1").feature("t1").set("initialstepbdf", "1e-6");
    } catch (Throwable e) { log("  initial step not set: " + e); }
  }

  static void box(Model model, String tag, int dim, String x0, String x1, String y0, String y1) {
    model.component("comp1").selection().create(tag, "Box");
    model.component("comp1").selection(tag).set("entitydim", dim);
    model.component("comp1").selection(tag).set("xmin", x0);
    model.component("comp1").selection(tag).set("xmax", x1);
    model.component("comp1").selection(tag).set("ymin", y0);
    model.component("comp1").selection(tag).set("ymax", y1);
    model.component("comp1").selection(tag).set("condition", "inside");
  }
}
