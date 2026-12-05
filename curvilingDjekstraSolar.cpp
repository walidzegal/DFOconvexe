#include "Nomad/nomad.hpp"
#include "Algos/Mads/Mads.hpp"
#include "Algos/Mads/MadsMegaIteration.hpp"
#include "Algos/SubproblemManager.hpp"

#include "Evaluator.hpp"
#include "Problem.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using Vec = std::vector<double>;

// CustomSearchMethodSOLAR.cpp
// Etape 1 : integration de SOLAR1 / MAXNRG_H1 dans l'exemple officiel
// CustomSearchMethod de NOMAD 4.6.0.
//
// IMPORTANT : cette version sert d'abord a valider l'integration SOLAR1.
// Le callback USER_SEARCH reste volontairement simple. La projection
// curviligne sera ajoutee seulement apres validation de cette version.

static constexpr size_t N = 9;
static constexpr size_t INTEGER_INDEX = 5; // x6

static constexpr double LB[N] = {
    1.0, 1.0, 20.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0
};

// UB[5] n'est pas utilisee comme borne NOMAD : x6 n'a pas de borne
// superieure dans les parametres de la baseline.
static constexpr double UB[N] = {
    40.0, 40.0, 250.0, 30.0, 30.0,
    std::numeric_limits<double>::infinity(),
    89.0, 20.0, 20.0
};

static constexpr double H_TOL_FINAL = 1e-10;

static bool g_bestFound = false;
static double g_bestF = std::numeric_limits<double>::infinity();
static double g_bestH = std::numeric_limits<double>::infinity();
static Vec g_bestX;


class My_Evaluator : public NOMAD::Evaluator
{
public:
    explicit My_Evaluator(const std::shared_ptr<NOMAD::EvalParameters>& p)
        : NOMAD::Evaluator(p, NOMAD::EvalType::BB)
    {}

    ~My_Evaluator() override = default;

    bool eval_x(NOMAD::EvalPoint& x,
                const NOMAD::Double& hMax,
                bool& countEval) const override;
};

bool My_Evaluator::eval_x(
    NOMAD::EvalPoint& x,
    const NOMAD::Double& hMax,
    bool& countEval) const
{
    (void)hMax;

    double solarPoint[N];

    for (size_t i = 0; i < N; ++i)
    {
        solarPoint[i] = x[i].todouble();
    }

    // ========================================================
    // CONTRAINTES A PRIORI
    // ========================================================

    const double PI = std::acos(-1.0);

    // c2 : surface du champ solaire
    const double c2 =
        (PI / 180.0)
        * solarPoint[2] * solarPoint[2]
        * (
            solarPoint[8] * solarPoint[8]
            - solarPoint[7] * solarPoint[7]
          )
        * solarPoint[6]
        - 1.95e6;

    // c3 : hauteur de la tour
    const double c3 =
        2.0 * solarPoint[0] - solarPoint[2];

    // c4 : distances minimale et maximale
    const double c4 =
        solarPoint[7] - solarPoint[8];

    // ========================================================
    // BARRIERE EXTREME A PRIORI
    // ========================================================

    if (c2 > 0.0 || c3 > 0.0 || c4 > 0.0)
    {
        // Aucune simulation SOLAR couteuse.
        countEval = false;

        // Les valeurs f, c1 et c5 ne sont pas connues.
        //
        // 1e20 est ici une sentinelle, PAS un objectif
        // calcule. La violation EB positive rend ce
        // candidat inadmissible dans NOMAD.
        //
        // Les valeurs analytiques c2, c3 et c4
        // sont conservees exactement.

        std::ostringstream oss;

        oss << std::setprecision(17)
            << 1e20 << " "
            << 1e20 << " "
            << c2   << " "
            << c3   << " "
            << c4   << " "
            << 1e20;

        x.setBBO(oss.str());

        return true;
    }

    // ========================================================
    // EVALUATION SOLAR
    // ========================================================

    std::vector<Problem> problems;
    create_problems(problems);

    const Problem* pb =
        find_problem(problems, "1");

    if (pb == nullptr)
    {
        std::cerr
            << "[SOLAR1] MAXNRG_H1 introuvable."
            << std::endl;

        countEval = false;
        return false;
    }

    std::ostringstream outputStream;

    ::Evaluator solarEvaluator(
        *pb,
        outputStream
    );

    solarEvaluator.set_x(solarPoint);

    const int xIndex = 0;
    const int solarSeed = 0;

    const double fidelity = 1.0;
    const int replications = 1;

    bool simulationCompleted = false;
    bool solarCountEval = false;
    bool verbose = false;

    std::string errorMessage;

    solarEvaluator.eval_x(
        xIndex,
        solarSeed,
        fidelity,
        replications,
        simulationCompleted,
        solarCountEval,
        errorMessage,
        verbose
    );

    // ========================================================
    // ECHEC OU INTERRUPTION SOLAR
    // ========================================================

    if (!simulationCompleted)
    {
        std::cerr
            << "[SOLAR1] Simulation interrompue : "
            << errorMessage
            << std::endl;

        countEval = solarCountEval;

        return false;
    }

    // ========================================================
    // SORTIES SOLAR
    // ========================================================

    solarEvaluator.display_outputs();

    const std::string outputs =
        outputStream.str();

    if (outputs.empty())
    {
        std::cerr
            << "[SOLAR1] Aucune sortie."
            << std::endl;

        countEval = solarCountEval;
        return false;
    }

    // f c1 c2 c3 c4 c5
    x.setBBO(outputs);

    // ========================================================
    // MEILLEURE SOLUTION REALISABLE
    // ========================================================

    std::istringstream values(outputs);

    double fValue = 0.0;
    double cValue = 0.0;
    double hSquared = 0.0;

    if (values >> fValue)
    {
        bool completeOutputs = true;

        for (size_t i = 0; i < 5; ++i)
        {
            if (!(values >> cValue))
            {
                completeOutputs = false;
                break;
            }

            const double violation =
                std::max(0.0, cValue);

            hSquared +=
                violation * violation;
        }

        if (completeOutputs)
        {
            const double hValue =
                std::sqrt(hSquared);

            if (hValue <= H_TOL_FINAL &&
                (!g_bestFound || fValue < g_bestF))
            {
                g_bestFound = true;
                g_bestF = fValue;
                g_bestH = hValue;

                g_bestX.assign(N, 0.0);

                for (size_t i = 0; i < N; ++i)
                {
                    g_bestX[i] =
                        x[i].todouble();
                }
            }
        }
    }

    countEval = solarCountEval;

    return true;
}
static void initAllParams(const std::shared_ptr<NOMAD::AllParameters>& p,
                          int nomadSeed)
{
    p->setAttributeValue("DIMENSION", N);
    p->setAttributeValue("SEED", nomadSeed);

    NOMAD::BBInputTypeList inputTypes = {
        NOMAD::BBInputType::CONTINUOUS,
        NOMAD::BBInputType::CONTINUOUS,
        NOMAD::BBInputType::CONTINUOUS,
        NOMAD::BBInputType::CONTINUOUS,
        NOMAD::BBInputType::CONTINUOUS,
        NOMAD::BBInputType::INTEGER,
        NOMAD::BBInputType::CONTINUOUS,
        NOMAD::BBInputType::CONTINUOUS,
        NOMAD::BBInputType::CONTINUOUS
    };

    p->setAttributeValue("BB_INPUT_TYPE", inputTypes);

    // Budget expérimental : 100 évaluations boîte noire.
    p->setAttributeValue("MAX_BB_EVAL", 100);

    NOMAD::Point x0(N);
    x0[0] = 8.0;
    x0[1] = 8.0;
    x0[2] = 150.0;
    x0[3] = 7.0;
    x0[4] = 7.0;
    x0[5] = 250.0;
    x0[6] = 45.0;
    x0[7] = 0.5;
    x0[8] = 5.0;
    p->setAttributeValue("X0", x0);

    p->setAttributeValue(
        "LOWER_BOUND",
        NOMAD::ArrayOfDouble(std::vector<double>(LB, LB + N)));

    NOMAD::ArrayOfDouble ub(N);
    ub[0] = 40.0;
    ub[1] = 40.0;
    ub[2] = 250.0;
    ub[3] = 30.0;
    ub[4] = 30.0;
    ub[5] = NOMAD::Double(); // x6 : aucune borne superieure
    ub[6] = 89.0;
    ub[7] = 20.0;
    ub[8] = 20.0;
    p->setAttributeValue("UPPER_BOUND", ub);

    NOMAD::BBOutputTypeList out = {

    NOMAD::BBOutputType::OBJ,

    // c1 : cout du systeme
    NOMAD::BBOutputType::PB,

    // c2 : surface du champ
    NOMAD::BBOutputType::EB,

    // c3 : 2*x1 - x3 <= 0
    NOMAD::BBOutputType::EB,

    // c4 : x8 - x9 <= 0
    NOMAD::BBOutputType::EB,

    // c5 : capacite du champ
    NOMAD::BBOutputType::PB
};

p->setAttributeValue(
    "BB_OUTPUT_TYPE",
    out
);
    p->setAttributeValue("BB_OUTPUT_TYPE", out);

    // Meme configuration Search que la baseline.
    p->setAttributeValue("QUAD_MODEL_SEARCH", false);
    p->setAttributeValue("SPECULATIVE_SEARCH", false);
    p->setAttributeValue("NM_SEARCH", false);

    // Active uniquement le mecanisme officiel USER_SEARCH.
    p->setAttributeValue("USER_SEARCH", true);

    // Ne pas activer ADS ici : on veut conserver MADS et son maillage.

    p->setAttributeValue("DISPLAY_DEGREE", 3);
    p->setAttributeValue(
        "DISPLAY_STATS",
        NOMAD::ArrayOfString("bbe ( sol ) obj h"));

    p->checkAndComply();
}

// ============================================================
// ETAT GLOBAL DE LA RECHERCHE CURVILIGNE
// ============================================================
//
// Inspiration FSP :
//     gamma_d(alpha) = Proj_C(x + alpha * Delta * d)
//
// Ici, le critere de succes reste celui de NOMAD.
//
// alpha est commun a tous les candidats d'un meme appel
// USER_METHOD_SEARCH.
// ============================================================

static double g_alphaCurv = 1.0;

// Reduction apres echec de la User Search.
static constexpr double THETA_CURV = 0.5;

// Facteur d'augmentation apres succes.
//
// Pour commencer prudemment, on utilise une augmentation faible.
// Elle pourra etre ajustee ensuite en fonction du protocole FSP retenu.
static constexpr double TAU_CURV = 1.025;

// Borne inferieure sur alpha.
static constexpr double ALPHA_MIN_CURV = 1e-6;

// Borne superieure de securite.
static constexpr double ALPHA_MAX_CURV = 1.0;


// ============================================================
// PROJECTION DU POINT SUR C
//
// C contient ici les contraintes connues explicitement :
// les bornes SOLAR1.
//
// IMPORTANT :
// - on projette le POINT;
// - on ne projette pas la direction;
// - x6, indice 5, est entiere.
// ============================================================

static Vec projectCurvilinearPoint(const Vec& x)
{
    // Dykstra sur l'intersection de trois ensembles convexes :
    //
    // B  : bornes de MAXNRG_H1
    // C3 : 2*x1 - x3 <= 0
    // C4 : x8 - x9 <= 0
    //
    // Indices C++ :
    // C3 : 2*x[0] - x[2] <= 0
    // C4 : x[7] - x[8] <= 0

    constexpr size_t MAX_DYKSTRA_SWEEPS = 1000;
    constexpr double DYKSTRA_TOL = 1e-12;

    Vec y(x);

    // Vecteurs de correction de Dykstra.
    Vec pBox(N, 0.0);
    Vec pC3(N, 0.0);
    Vec pC4(N, 0.0);

    // --------------------------------------------------------
    // Projection sur la boîte des bornes SOLAR1
    // --------------------------------------------------------
    auto projectBox = [](const Vec& z)
    {
        Vec projected(z);

        for (size_t i = 0; i < N; ++i)
        {
            projected[i] =
                std::max(LB[i], projected[i]);

            if (std::isfinite(UB[i]))
            {
                projected[i] =
                    std::min(UB[i], projected[i]);
            }
        }

        return projected;
    };

    // --------------------------------------------------------
    // Projection sur C3 :
    //
    //     2*x1 - x3 <= 0
    //
    // a = (2, 0, -1, 0, ..., 0)
    // ||a||^2 = 5
    // --------------------------------------------------------
    auto projectC3 = [](const Vec& z)
    {
        Vec projected(z);

        const double violation =
            2.0 * projected[0] - projected[2];

        if (violation > 0.0)
        {
            projected[0] -=
                2.0 * violation / 5.0;

            projected[2] +=
                violation / 5.0;
        }

        return projected;
    };

    // --------------------------------------------------------
    // Projection sur C4 :
    //
    //     x8 - x9 <= 0
    //
    // a = (0, ..., 0, 1, -1)
    // ||a||^2 = 2
    // --------------------------------------------------------
    auto projectC4 = [](const Vec& z)
    {
        Vec projected(z);

        const double violation =
            projected[7] - projected[8];

        if (violation > 0.0)
        {
            projected[7] -=
                violation / 2.0;

            projected[8] +=
                violation / 2.0;
        }

        return projected;
    };

    // --------------------------------------------------------
    // Boucle de Dykstra
    // --------------------------------------------------------
    for (size_t sweep = 0;
         sweep < MAX_DYKSTRA_SWEEPS;
         ++sweep)
    {
        const Vec yOld(y);

        // ---------- Ensemble B : boîte ----------
        Vec z(N);
        for (size_t i = 0; i < N; ++i)
        {
            z[i] = y[i] + pBox[i];
        }

        Vec yNew = projectBox(z);

        for (size_t i = 0; i < N; ++i)
        {
            pBox[i] = z[i] - yNew[i];
        }

        y = yNew;

        // ---------- Ensemble C3 ----------
        for (size_t i = 0; i < N; ++i)
        {
            z[i] = y[i] + pC3[i];
        }

        yNew = projectC3(z);

        for (size_t i = 0; i < N; ++i)
        {
            pC3[i] = z[i] - yNew[i];
        }

        y = yNew;

        // ---------- Ensemble C4 ----------
        for (size_t i = 0; i < N; ++i)
        {
            z[i] = y[i] + pC4[i];
        }

        yNew = projectC4(z);

        for (size_t i = 0; i < N; ++i)
        {
            pC4[i] = z[i] - yNew[i];
        }

        y = yNew;

        // ---------- Critère d'arrêt ----------
        double diffInf = 0.0;
        double normInf = 0.0;

        for (size_t i = 0; i < N; ++i)
        {
            diffInf = std::max(
                diffInf,
                std::abs(y[i] - yOld[i])
            );

            normInf = std::max(
                normInf,
                std::abs(yOld[i])
            );
        }

        if (diffInf <=
            DYKSTRA_TOL * (1.0 + normInf))
        {
            break;
        }
    }

    // --------------------------------------------------------
    // Variable entière x6
    //
    // x6 n'intervient ni dans C3 ni dans C4. Son arrondi ne
    // peut donc pas réintroduire une violation linéaire.
    // --------------------------------------------------------
    y[INTEGER_INDEX] =
        std::round(y[INTEGER_INDEX]);

    y[INTEGER_INDEX] =
        std::max(
            LB[INTEGER_INDEX],
            y[INTEGER_INDEX]
        );

    return y;
}


// ============================================================
// CALLBACK DE GENERATION
//
// USER_METHOD_SEARCH
//
// Pour l'iteration courante :
//
//     alpha = alpha_k
//
// est FIXE pour tous les candidats.
//
// Les candidats sont :
//
//     gamma_i(alpha_k)
//       = Proj_C(
//           x_k
//           + alpha_k * Delta_k * d_i
//         )
//
// Dans cette version FSP de reference :
//
//     d_i in {+e_i, -e_i}
//
// soit 2N directions.
//
// NOMAD effectue ensuite les evaluations et decide du succes.
// ============================================================

bool userSearchCallbackFn(
    const NOMAD::Step& step,
    NOMAD::EvalPointSet& trialPoints)
{
    auto mads =
        dynamic_cast<const NOMAD::Mads*>(
            step.getRootAlgorithm()
        );

    if (nullptr == mads)
    {
        throw NOMAD::Exception(
            __FILE__,
            __LINE__,
            "FSP curvilinear search: No Mads available."
        );
    }


    // --------------------------------------------------------
    // Barriere courante
    // --------------------------------------------------------

    auto barrier =
        mads->getMegaIterationBarrier();

    if (nullptr == barrier)
    {
        throw NOMAD::Exception(
            __FILE__,
            __LINE__,
            "FSP curvilinear search: No barrier available."
        );
    }


    // --------------------------------------------------------
    // Centre courant
    // --------------------------------------------------------

    auto frameCenter =
        barrier->getFirstPoint();

    if (nullptr == frameCenter)
    {
        return false;
    }


    // --------------------------------------------------------
    // Maillage MADS courant
    // --------------------------------------------------------

    auto mesh =
        step.getIterationMesh();

    if (nullptr == mesh)
    {
        throw NOMAD::Exception(
            __FILE__,
            __LINE__,
            "FSP curvilinear search: No mesh available."
        );
    }


    const NOMAD::ArrayOfDouble frameSize =
        mesh->getDeltaFrameSize();


    // --------------------------------------------------------
    // Conversion du centre en Vec
    // --------------------------------------------------------

    Vec center(N);

    for (size_t j = 0; j < N; ++j)
    {
        center[j] =
            (*frameCenter)[j].todouble();
    }


    // --------------------------------------------------------
    // alpha_k est fige pour TOUT cet appel.
    // --------------------------------------------------------

    const double alpha =
        g_alphaCurv;


    trialPoints.clear();

    size_t generated = 0;
    size_t rejectedCenter = 0;
    size_t rejectedDuplicate = 0;


    // ========================================================
    // Ensemble de directions FSP :
    //
    // +e1, -e1, ..., +eN, -eN
    //
    // Tous utilisent le MEME alpha.
    // ========================================================

    for (size_t idir = 0;
         idir < N;
         ++idir)
    {
        for (int sign = 1;
             sign >= -1;
             sign -= 2)
        {
            // ------------------------------------------------
            // x + alpha * Delta * d
            //
            // Ici d = +/- e_idir
            // ------------------------------------------------

            Vec trial = center;


            trial[idir] +=
                alpha
                * frameSize[idir].todouble()
                * static_cast<double>(sign);


            // ------------------------------------------------
            // Projection DU POINT
            // ------------------------------------------------

            const Vec projected =
                projectCurvilinearPoint(trial);


            // ------------------------------------------------
            // Rejeter projection = centre
            // ------------------------------------------------

            double distanceCenter = 0.0;

            for (size_t j = 0;
                 j < N;
                 ++j)
            {
                distanceCenter +=
                    std::abs(
                        projected[j]
                        - center[j]
                    );
            }


            if (distanceCenter <= 1e-12)
            {
                ++rejectedCenter;
                continue;
            }


            // ------------------------------------------------
            // EvalPoint NOMAD
            // ------------------------------------------------

            NOMAD::EvalPoint ep(N);

            for (size_t j = 0;
                 j < N;
                 ++j)
            {
                ep[j] =
                    projected[j];
            }


            // EvalPointSet elimine egalement certains doublons.
            const auto before =
                trialPoints.size();

            trialPoints.insert(ep);

            if (trialPoints.size() == before)
            {
                ++rejectedDuplicate;
                continue;
            }


            ++generated;


            // ------------------------------------------------
            // Trace de validation
            // ------------------------------------------------

            std::cout
                << "[FSP CURVILINEAR]"
                << " alpha=" << alpha
                << " dir=" << idir
                << " sign=" << sign
                << " point=(";

            for (size_t j = 0;
                 j < N;
                 ++j)
            {
                if (j)
                {
                    std::cout << " ";
                }

                std::cout
                    << projected[j];
            }

            std::cout
                << ")"
                << std::endl;
        }
    }


    std::cout
        << "[FSP CURVILINEAR SUMMARY]"
        << " alpha=" << alpha
        << " generated=" << generated
        << " rejected_center=" << rejectedCenter
        << " rejected_duplicate=" << rejectedDuplicate
        << std::endl;


    return (generated > 0);
}


// ============================================================
// CALLBACK POST-EVALUATION
//
// USER_METHOD_SEARCH_END
//
// Celui-ci est appele APRES que NOMAD a evalue les candidats.
//
// Le critere de succes est donc entierement celui de NOMAD.
//
// Convention retenue :
//
// FULL_SUCCESS ou PARTIAL_SUCCESS
//     -> alpha augmente legerement
//
// UNSUCCESSFUL / NO_TRIALS
//     -> alpha diminue
//
// alpha n'est JAMAIS modifie dans le callback de generation.
// ============================================================

bool userSearchEndCallbackFn(
    const NOMAD::Step& step)
{
    const NOMAD::SuccessType success =
        step.getSuccessType();


    const double alphaOld =
        g_alphaCurv;


    // --------------------------------------------------------
    // Succès reconnu par NOMAD
    // --------------------------------------------------------

    if (success >=
        NOMAD::SuccessType::PARTIAL_SUCCESS)
    {
        g_alphaCurv =
            std::min(
                ALPHA_MAX_CURV,
                TAU_CURV * g_alphaCurv
            );
    }

    // --------------------------------------------------------
    // Echec de la Search
    // --------------------------------------------------------

    else
    {
        g_alphaCurv =
            std::max(
                ALPHA_MIN_CURV,
                THETA_CURV * g_alphaCurv
            );
    }


    std::cout
        << "[FSP CURVILINEAR END]"
        << " success="
        << NOMAD::enumStr(success)
        << " alpha_old="
        << alphaOld
        << " alpha_new="
        << g_alphaCurv
        << std::endl;


    return true;
}


int main(int argc, char** argv)
{
    
    int nomadSeed = 0;

    if (argc >= 2)
        nomadSeed = std::stoi(argv[1]);
    std::cout << "MODE = NOMAD_CURVILIGNE" << std::endl;
    std::cout << "NOMAD SEED = " << nomadSeed << std::endl;

    // Reinitialisation pour une execution propre.
    g_bestFound = false;
    g_bestF = std::numeric_limits<double>::infinity();
    g_bestH = std::numeric_limits<double>::infinity();
    g_bestX.clear();
    g_alphaCurv = 1.0;
    NOMAD::MainStep mainStep;

    auto params = std::make_shared<NOMAD::AllParameters>();
    initAllParams(params, nomadSeed);
    mainStep.setAllParameters(params);

    std::unique_ptr<My_Evaluator> evaluator(
        new My_Evaluator(params->getEvalParams()));
    mainStep.setEvaluator(std::move(evaluator));

    // Callback officiel NOMAD. Aucun changement de src/Algos/Mads/Search.cpp.
    mainStep.addCallback<NOMAD::MadsCallbackType::USER_METHOD_SEARCH>(
        userSearchCallbackFn);
    mainStep.addCallback<
    NOMAD::MadsCallbackType::USER_METHOD_SEARCH_END
    >(
        userSearchEndCallbackFn
    );    

    mainStep.start();
    mainStep.run();
    mainStep.end();

    std::cout << "\n=============================================\n";
    std::cout << "       MEILLEURE SOLUTION TROUVEE\n";
    std::cout << "       (h <= " << H_TOL_FINAL << ")\n";
    std::cout << "=============================================\n";

    if (g_bestFound) {
        std::cout << std::setprecision(17);
        std::cout << "x = (";

        for (size_t i = 0; i < g_bestX.size(); ++i) {
            if (i)
                std::cout << " ";
            std::cout << g_bestX[i];
        }

        std::cout << ")\n";
        std::cout << "f = " << g_bestF << "\n";
        std::cout << "h = " << g_bestH << "\n";
    }
    else {
        std::cout << "Aucune evaluation avec h <= "
                  << H_TOL_FINAL
                  << " n'a ete trouvee.\n";
    }

    std::cout << "=============================================\n";
    return 0;
}
